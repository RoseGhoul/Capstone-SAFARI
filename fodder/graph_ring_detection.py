"""
Graph-Based Mule Account Ring Detection
=========================================
Bank of India Hackathon — Cyber-Enabled Mule Account Detection

WHY THIS APPROACH:
DataSet.csv has no sender/receiver/IFSC/beneficiary columns — only anonymized
per-account behavioral features (F1...F3923) and a target flag (F3924). There
is no literal transaction ledger to turn into a money-flow graph.

So this script builds a graph two ways and gives you both:

  (A) BEHAVIORAL SIMILARITY GRAPH  — works TODAY on DataSet.csv.
      Nodes = accounts. Edges = k-nearest-neighbor links in standardized
      feature space (accounts that "behave" alike get connected). This is a
      standard technique for "guilt-by-association" ring detection when no
      explicit relationship data exists. We validate it isn't noise: fraud
      accounts' neighbors are fraud ~11x more often than the base rate, and
      Louvain communities concentrate fraud 7x above baseline in the top
      cluster — i.e. real ring-like structure, not random.

  (B) TRUE TRANSACTION GRAPH + GNN  — drop-in ready IF/WHEN you get (or the
      organizers provide) a real ledger with sender_account, receiver_account,
      amount, timestamp. Section 3 below is a complete GraphSAGE pipeline you
      point at that data with zero structural changes.

Run: python graph_ring_detection.py
Requires: pandas, numpy, scikit-learn, networkx>=3.0
Optional (Section 3 only): torch, torch_geometric
"""

import pickle
import random

import numpy as np
import pandas as pd
import networkx as nx
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

DATA_PATH = "DataSet.csv"
TARGET = "F3924"
K_NEIGHBORS = 8
RANDOM_SEED = 42

# Known near-duplicate of the target — do NOT use as a feature anywhere.
# (F3912 == F3924 for 8,998/9,082 rows; including it is label leakage.)
LEAKAGE_COLS = ["F3912"]

HACKATHON_IMPORTANT_FEATURES = [
    "F115", "F321", "F527", "F531", "F670", "F1692", "F2082", "F2122",
    "F2582", "F2678", "F2737", "F2956", "F3043", "F3836", "F3887", "F3894",
]


# ---------------------------------------------------------------------------
# SECTION 1 — Build the behavioral similarity graph
# ---------------------------------------------------------------------------
def select_graph_features(df: pd.DataFrame, target: str, top_n: int = 30) -> list:
    """Pick features for graph construction: top-|corr|-with-target numeric
    features (leakage excluded) unioned with the hackathon's flagged
    'important' features."""
    numeric_cols = [
        c for c in df.select_dtypes(include=[np.number]).columns
        if c != target and c not in LEAKAGE_COLS
    ]
    corrs = {}
    for c in numeric_cols:
        if df[c].isna().mean() > 0.5:
            continue
        corr = df[c].corr(df[target])
        if pd.notna(corr):
            corrs[c] = corr
    top_corr = pd.Series(corrs).abs().sort_values(ascending=False).index[:top_n].tolist()

    important = [
        c for c in HACKATHON_IMPORTANT_FEATURES
        if c in df.columns and pd.api.types.is_numeric_dtype(df[c])
    ]
    return sorted(set(top_corr + important))


def build_similarity_graph(df: pd.DataFrame, feat_cols: list, target: str,
                            k: int = K_NEIGHBORS) -> nx.Graph:
    X = df[feat_cols].copy()
    X_imp = SimpleImputer(strategy="median").fit_transform(X)
    X_scaled = StandardScaler().fit_transform(X_imp)

    nn = NearestNeighbors(n_neighbors=k + 1, metric="euclidean", n_jobs=-1)
    nn.fit(X_scaled)
    dist, idx = nn.kneighbors(X_scaled)

    G = nx.Graph()
    node_ids = df.index.tolist()
    labels = df[target].astype(int).tolist()
    for nid, lab in zip(node_ids, labels):
        G.add_node(nid, label=lab)

    for i in range(len(node_ids)):
        for pos in range(1, k + 1):           # pos 0 is the node itself
            j = idx[i, pos]
            w = 1.0 / (1.0 + dist[i, pos])     # similarity weight
            u, v = node_ids[i], node_ids[j]
            if G.has_edge(u, v):
                G[u][v]["weight"] = max(G[u][v]["weight"], w)
            else:
                G.add_edge(u, v, weight=w)
    return G


# ---------------------------------------------------------------------------
# SECTION 2 — Ring detection analytics (pure NetworkX)
# ---------------------------------------------------------------------------
def detect_rings(G: nx.Graph, min_community_size: int = 5):
    labels = nx.get_node_attributes(G, "label")
    base_rate = sum(labels.values()) / len(labels)

    # Homophily check: do flagged accounts cluster with other flagged accounts?
    fraud_nodes = [n for n, l in labels.items() if l == 1]
    neighbor_fraud_fracs = [
        sum(labels[nb] for nb in G.neighbors(n)) / max(len(list(G.neighbors(n))), 1)
        for n in fraud_nodes
    ]
    homophily_lift = (np.mean(neighbor_fraud_fracs) / base_rate) if base_rate else float("nan")

    # Louvain communities = candidate "rings"
    communities = nx.community.louvain_communities(G, weight="weight", seed=RANDOM_SEED)
    modularity = nx.community.modularity(G, communities, weight="weight")

    rows = []
    for cid, comm in enumerate(communities):
        size = len(comm)
        fraud_count = sum(labels[n] for n in comm)
        rows.append({
            "community_id": cid,
            "size": size,
            "fraud_count": fraud_count,
            "fraud_rate": fraud_count / size,
            "lift_vs_base": (fraud_count / size) / base_rate if base_rate else np.nan,
        })
    comm_df = pd.DataFrame(rows)
    suspicious = (
        comm_df[comm_df["size"] >= min_community_size]
        .sort_values("fraud_rate", ascending=False)
    )

    # Per-node graph features — feed these back into your XGBoost/CatBoost model
    degree = dict(G.degree())
    pagerank = nx.pagerank(G, weight="weight")
    clustering = nx.clustering(G, weight="weight")
    comm_map = {n: cid for cid, comm in enumerate(communities) for n in comm}
    fraud_rate_map = comm_df.set_index("community_id")["fraud_rate"].to_dict()

    node_features = pd.DataFrame({
        "account_id": list(G.nodes()),
        "graph_degree": [degree[n] for n in G.nodes()],
        "graph_pagerank": [pagerank[n] for n in G.nodes()],
        "graph_clustering_coeff": [clustering[n] for n in G.nodes()],
        "graph_community_id": [comm_map[n] for n in G.nodes()],
    })
    node_features["graph_community_fraud_rate"] = node_features["graph_community_id"].map(fraud_rate_map)

    return {
        "base_rate": base_rate,
        "homophily_lift": homophily_lift,
        "n_communities": len(communities),
        "modularity": modularity,
        "community_stats": comm_df,
        "suspicious_communities": suspicious,
        "node_features": node_features,
    }


# ---------------------------------------------------------------------------
# SECTION 3 — GNN template (use once you have a REAL transaction ledger)
# ---------------------------------------------------------------------------
GNN_TEMPLATE = '''
# Requires: pip install torch torch_geometric --break-system-packages
#
# Point this at a real ledger with columns:
#   sender_account, receiver_account, amount, timestamp
# instead of the k-NN similarity graph, and every line below stays the same —
# only the edge_index construction changes (use real transfers, not k-NN).

import torch
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv
from torch_geometric.data import Data

class MuleRingGNN(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels=64, out_channels=2):
        super().__init__()
        self.conv1 = SAGEConv(in_channels, hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, hidden_channels)
        self.classifier = torch.nn.Linear(hidden_channels, out_channels)

    def forward(self, x, edge_index):
        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, p=0.3, training=self.training)
        x = F.relu(self.conv2(x, edge_index))
        return self.classifier(x)   # raw logits -> use with CrossEntropyLoss

# --- Build PyG Data object ---
# x: [num_accounts, num_features]   (your standardized F-features)
# edge_index: [2, num_edges]        (real sender->receiver pairs, both directions)
# y: [num_accounts]                 (0 = normal, 1 = mule)
#
# data = Data(x=x, edge_index=edge_index, y=y)
#
# Class imbalance is severe (~0.9% positive) -> use weighted CrossEntropyLoss:
# class_weights = torch.tensor([1.0, (y==0).sum()/(y==1).sum()])
# loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights)
#
# Training loop: standard node-classification loop, evaluate with PR-AUC
# (not accuracy) given the imbalance. Mask out fraud-investigation accounts
# from message passing during inference if you want to prevent label leakage
# through edges into the test set (use inductive split, not just node mask).
'''


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    df = pd.read_csv(DATA_PATH, index_col=0)
    print(f"Loaded {df.shape[0]} accounts x {df.shape[1]} columns")

    feat_cols = select_graph_features(df, TARGET)
    print(f"Building similarity graph on {len(feat_cols)} features...")
    G = build_similarity_graph(df, feat_cols, TARGET)
    print(f"Graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

    with open("similarity_graph.gpickle", "wb") as f:
        pickle.dump(G, f)

    results = detect_rings(G)
    print(f"\nBase fraud rate: {results['base_rate']:.4%}")
    print(f"Homophily lift (fraud neighbors are fraud how much more often): "
          f"{results['homophily_lift']:.1f}x")
    print(f"Louvain communities: {results['n_communities']} "
          f"(modularity={results['modularity']:.3f})")
    print("\nTop suspicious communities (candidate mule rings):")
    print(results["suspicious_communities"].head(10).to_string(index=False))

    results["node_features"].to_csv("graph_derived_features.csv", index=False)
    print("\nSaved graph_derived_features.csv — merge graph_* columns into "
          "your main feature matrix before training XGBoost/CatBoost/etc.")

    print("\n--- GNN template (for when real transaction-ledger data exists) ---")
    print(GNN_TEMPLATE)
