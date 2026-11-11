import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_auc_score
from utils import logger, time_block
import config

# Set premium styling aesthetics
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
    "figure.titlesize": 16,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "grid.alpha": 0.3,
    "grid.color": "#cccccc"
})

# Premium color palette definitions
COLOR_NORMAL = "#2b5c8f"    # Deep Navy Blue
COLOR_FRAUD = "#d9534f"     # Crimson Red
COLOR_SUSPECTED = "#f0ad4e" # Muted Orange
COLOR_PASS = "#5cb85c"      # Soft Green
COLOR_FAIL = "#d9534f"      # Coral Red
PALETTE_SCAM = ["#428bca", "#5cb85c", "#f0ad4e", "#d9534f", "#9b59b6", "#1abc9c", "#34495e"]

def create_plots(df: pd.DataFrame) -> None:
    """Generates all requested visual analysis plots (Phase 5)."""
    logger.info("Starting Phase 5: Exploratory Data Analysis & Visualization")
    os.makedirs(config.OUTPUTS_DIR, exist_ok=True)
    
    # 1. Stratified sampling for plotting to conserve memory and maintain speed
    fraud_df = df[df["app_fraud_label"] == 1]
    non_fraud_df = df[df["app_fraud_label"] == 0]
    
    # Take all fraud cases, and sample 100k non-fraud cases
    sample_size = min(100000, len(non_fraud_df))
    non_fraud_sample = non_fraud_df.sample(n=sample_size, random_state=42)
    
    df_plot = pd.concat([fraud_df, non_fraud_sample], ignore_index=True)
    logger.info(f"EDA subset created. Fraud count: {len(fraud_df):,}, Non-fraud sample: {len(non_fraud_sample):,}")
    
    # --- Plot 1: Fraud vs Non-Fraud Class Balance (Pie) ---
    plot_class_balance(df)
    
    # --- Plot 2: Transaction Amount Distribution (KDE/Boxplot) ---
    plot_amount_distribution(df_plot)
    
    # --- Plot 3: Scam Types Distribution (Bar) ---
    plot_scam_types(df)
    
    # --- Plot 4: CoP Success Rate comparison (Grouped Bar) ---
    plot_cop_rates(df_plot)
    
    # --- Plot 5: Beneficiary Risk Score Distribution (Histogram) ---
    plot_beneficiary_risk(df_plot)
    
    # --- Plot 6: Customer Behaviour (Velocity vs Amount Scatter) ---
    plot_velocity_vs_amount(df_plot)
    
    # --- Plot 7: Correlation Heatmap ---
    plot_correlation_heatmap(df_plot)
    
    # --- Plot 8: Leakage Verification Scores (New) ---
    plot_leakage_auc(df)
    
    logger.info("Phase 5 complete. Plots saved inside outputs/")

def plot_class_balance(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(6, 6))
    
    # original fraud vs newly suspected vs normal
    counts = [
        (df["isFraud"] == 1).sum(),
        (df["app_fraud_suspected"] == 1).sum(),
        (df["app_fraud_label"] == 0).sum()
    ]
    labels = ["Original Fraud (ATO)", "Suspected APP Fraud", "Legitimate"]
    colors = [COLOR_FRAUD, COLOR_SUSPECTED, COLOR_NORMAL]
    
    # Don't draw tiny labels if counts are too small, show percentage in legend instead
    wedges, texts, autotexts = ax.pie(
        counts, 
        labels=None, 
        autopct="%1.2f%%", 
        startangle=90, 
        colors=colors,
        textprops=dict(color="black", weight="bold"),
        pctdistance=0.8
    )
    
    # Draw circle in the middle for donut look
    centre_circle = plt.Circle((0,0),0.60,fc='white')
    fig.gca().add_artist(centre_circle)
    
    ax.legend(
        wedges, 
        [f"{labels[i]} ({counts[i]:,})" for i in range(len(labels))],
        title="Transaction Categories", 
        loc="center left", 
        bbox_to_anchor=(1, 0.5)
    )
    
    ax.set_title("APP Fraud Label Refinement Overview", pad=20, weight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(config.OUTPUTS_DIR, "fraud_vs_non_fraud.png"), dpi=150)
    plt.close()

def plot_amount_distribution(df_plot: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # KDE plot of log amount
    sns.kdeplot(
        data=df_plot, 
        x="amount", 
        hue="app_fraud_label", 
        log_scale=True, 
        common_norm=False, 
        fill=True, 
        palette={0: COLOR_NORMAL, 1: COLOR_FRAUD, "0": COLOR_NORMAL, "1": COLOR_FRAUD},
        ax=axes[0]
    )
    axes[0].set_title("Log Amount Density (Fraud vs Normal)", weight="bold")
    axes[0].set_xlabel("Transaction Amount (Log Scale)")
    axes[0].set_ylabel("Density")
    
    # Boxplot of amounts
    sns.boxplot(
        data=df_plot, 
        y="amount", 
        x="app_fraud_label", 
        palette={0: COLOR_NORMAL, 1: COLOR_FRAUD, "0": COLOR_NORMAL, "1": COLOR_FRAUD},
        ax=axes[1]
    )
    axes[1].set_yscale("log")
    axes[1].set_title("Transaction Amount Distribution Boxplot", weight="bold")
    axes[1].set_xticklabels(["Legitimate", "APP Fraud"])
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Transaction Amount (Log Scale)")
    
    plt.suptitle("Transaction Amount Profile", y=0.98, weight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(config.OUTPUTS_DIR, "transaction_amount_dist.png"), dpi=150)
    plt.close()

def plot_scam_types(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    
    fraud_df = df[df["app_fraud_label"] == 1]
    scam_counts = fraud_df["fraud_category"].value_counts().drop("Normal", errors="ignore")
    
    if len(scam_counts) > 0:
        sns.barplot(
            x=scam_counts.values, 
            y=scam_counts.index, 
            palette="YlOrRd_r" if "YlOrRd_r" in plt.colormaps() else "flare",
            ax=ax
        )
        
        # Add labels to bars
        for i, v in enumerate(scam_counts.values):
            ax.text(v + (v * 0.01), i, f" {v:,} ({v / len(fraud_df) * 100:.1f}%)", va="center", fontweight="bold")
            
        ax.set_title("Distribution of APP Scam Types", weight="bold", pad=15)
        ax.set_xlabel("Fraudulent Transactions Count")
        ax.set_ylabel("Scam Category")
        
        # Maximize spacing for labels
        plt.xlim(0, max(scam_counts.values) * 1.25)
    else:
        ax.text(0.5, 0.5, "No APP Fraud Labeled Rows Found", ha="center", va="center")
        
    plt.tight_layout()
    plt.savefig(os.path.join(config.OUTPUTS_DIR, "scam_types_dist.png"), dpi=150)
    plt.close()

def plot_cop_rates(df_plot: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # Calculate CoP Pass/Fail proportions per class
    cop_counts = df_plot.groupby(["app_fraud_label", "cop_result"], observed=False).size().unstack(fill_value=0)
    cop_pct = cop_counts.div(cop_counts.sum(axis=1), axis=0) * 100
    
    # Plot grouped bar
    cop_pct.plot(
        kind="bar", 
        stacked=False, 
        color=[COLOR_FAIL, COLOR_PASS], 
        ax=ax,
        width=0.6
    )
    
    ax.set_title("Confirmation of Payee (CoP) Results Comparison", weight="bold", pad=15)
    ax.set_xticklabels(["Legitimate", "APP Fraud"], rotation=0)
    ax.set_xlabel("")
    ax.set_ylabel("Percentage (%)")
    ax.legend(["CoP FAIL (Mismatch)", "CoP PASS (Match)"], loc="best")
    
    # Add values on top of bars
    for p in ax.patches:
        height = p.get_height()
        if height > 0:
            ax.annotate(f"{height:.1f}%", (p.get_x() + p.get_width()/2., height + 1), ha='center', fontweight="bold")
            
    plt.ylim(0, 110)
    plt.tight_layout()
    plt.savefig(os.path.join(config.OUTPUTS_DIR, "cop_success_rate.png"), dpi=150)
    plt.close()

def plot_beneficiary_risk(df_plot: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(9, 6))
    
    sns.histplot(
        data=df_plot, 
        x="beneficiary_risk_score", 
        hue="app_fraud_label", 
        element="step", 
        stat="density", 
        common_norm=False, 
        fill=True,
        palette={0: COLOR_NORMAL, 1: COLOR_FRAUD, "0": COLOR_NORMAL, "1": COLOR_FRAUD},
        bins=30,
        ax=ax
    )
    
    ax.set_title("Beneficiary Account Risk Score Distribution", weight="bold", pad=15)
    ax.set_xlabel("Beneficiary Risk Score (0.0 to 1.0)")
    ax.set_ylabel("Density")
    ax.legend(["APP Fraud", "Legitimate"], title="Label")
    
    plt.tight_layout()
    plt.savefig(os.path.join(config.OUTPUTS_DIR, "beneficiary_risk_dist.png"), dpi=150)
    plt.close()

def plot_velocity_vs_amount(df_plot: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(9, 6))
    
    # Scatter of Velocity 24h vs log Amount
    sns.scatterplot(
        data=df_plot, 
        x="transaction_velocity_24h", 
        y="amount", 
        hue="app_fraud_label", 
        alpha=0.6, 
        palette={0: COLOR_NORMAL, 1: COLOR_FRAUD, "0": COLOR_NORMAL, "1": COLOR_FRAUD},
        ax=ax
    )
    
    ax.set_yscale("log")
    ax.set_title("Transaction Velocity (24h) vs Amount", weight="bold", pad=15)
    ax.set_xlabel("Transaction Velocity (Last 24 Hours)")
    ax.set_ylabel("Transaction Amount (Log Scale)")
    ax.legend(title="APP Fraud Label")
    
    plt.tight_layout()
    plt.savefig(os.path.join(config.OUTPUTS_DIR, "customer_behaviour_dist.png"), dpi=150)
    plt.close()

def plot_correlation_heatmap(df_plot: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(12, 10))
    
    numeric_cols = [
        "amount", 
        "customer_transaction_count", 
        "customer_avg_transaction",
        "customer_std_transaction",
        "customer_max_transaction",
        "customer_amount_zscore",
        "amount_vs_average_ratio",
        "beneficiary_transaction_count",
        "beneficiary_total_received",
        "beneficiary_avg_received",
        "beneficiary_unique_senders",
        "beneficiary_age_days",
        "beneficiary_risk_score",
        "balance_change_ratio",
        "transfer_percentage_of_balance",
        "transaction_velocity_1h",
        "transaction_velocity_24h",
        "victim_previous_fraud_count",
        "victim_risk_score",
        "app_fraud_label"
    ]
    
    # Compute correlation
    corr_matrix = df_plot[numeric_cols].corr()
    
    # Mask to show only lower triangle
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    
    # Draw heatmap
    sns.heatmap(
        corr_matrix, 
        mask=mask, 
        cmap="coolwarm", 
        vmax=1.0, 
        vmin=-1.0, 
        center=0,
        square=True, 
        linewidths=.5, 
        cbar_kws={"shrink": .8},
        annot=False,
        ax=ax
    )
    
    ax.set_title("Correlation Heatmap of Engineered Features", weight="bold", pad=20)
    plt.tight_layout()
    plt.savefig(os.path.join(config.OUTPUTS_DIR, "correlation_heatmap.png"), dpi=150)
    plt.close()

def plot_leakage_auc(df: pd.DataFrame) -> None:
    """Calculates and plots AUC values of synthetic features to visualize leakage checks."""
    fig, ax = plt.subplots(figsize=(8, 6))
    
    synthetic_cols = [
        "cop_result", "cop_override", "call_before_transaction", 
        "sms_before_transaction", "first_time_payee", "beneficiary_known",
        "victim_previous_fraud_count", "victim_risk_score", "beneficiary_age_days",
        "beneficiary_risk_score", "customer_age", "account_age_days"
    ]
    
    y = df["isFraud"].values
    aucs = []
    names = []
    
    for col in synthetic_cols:
        if col not in df.columns:
            continue
        try:
            x = df[col]
            if x.dtype.name in ['category', 'object', 'string']:
                category_means = df.groupby(col, observed=False)["isFraud"].mean()
                encoded_x = x.map(category_means).fillna(0.0)
            else:
                encoded_x = x.fillna(0.0)
            
            auc = roc_auc_score(y, encoded_x)
            auc = max(auc, 1.0 - auc)
            aucs.append(auc)
            names.append(col)
        except Exception:
            pass
            
    # Sort
    idx = np.argsort(aucs)
    aucs = [aucs[i] for i in idx]
    names = [names[i] for i in idx]
    
    # Plot bars
    bars = ax.barh(names, aucs, color="#5bc0de")
    
    # Draw threshold line
    ax.axvline(config.LEAKAGE_AUC_THRESHOLD, color="red", linestyle="--", linewidth=1.5, label=f"Leakage Limit ({config.LEAKAGE_AUC_THRESHOLD})")
    
    # Add values on bars
    for bar in bars:
        width = bar.get_width()
        ax.text(width + 0.01, bar.get_y() + bar.get_height()/2, f"{width:.3f}", va="center", ha="left", fontweight="bold", fontsize=9)
        
    ax.set_title("Predictive Power (AUC) vs. Ground Truth Label", weight="bold", pad=15)
    ax.set_xlabel("ROC-AUC Score")
    ax.set_ylabel("Synthetic Features")
    ax.set_xlim(0.4, 1.05)
    ax.legend(loc="lower right")
    
    plt.tight_layout()
    plt.savefig(os.path.join(config.OUTPUTS_DIR, "leakage_audit_auc.png"), dpi=150)
    plt.close()
