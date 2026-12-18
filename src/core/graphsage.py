"""
Pure-PyTorch 2-layer GraphSAGE (mean aggregator) for citation link prediction.
Lives behind the optional `[gnn]` extra (`torch`); skips gracefully if torch is missing.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Sequence, Tuple

import networkx as nx
import numpy as np
from sklearn.metrics import roc_auc_score

from core.schemas import LinkPredictionMetrics

logger = logging.getLogger(__name__)

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    torch = None  # type: ignore
    nn = None  # type: ignore
    F = None  # type: ignore


def _build_adj_mean_matrix(G: nx.DiGraph, node_list: List[int]) -> np.ndarray:
    """Build row-normalized adjacency matrix (undirected for message passing) with self-avoidance."""
    n = len(node_list)
    idx_map = {nid: i for i, nid in enumerate(node_list)}
    adj = np.zeros((n, n), dtype=np.float32)
    for u, v in G.edges():
        iu = idx_map.get(int(u))
        iv = idx_map.get(int(v))
        if iu is not None and iv is not None and iu != iv:
            adj[iu, iv] = 1.0
            adj[iv, iu] = 1.0
    deg = adj.sum(axis=1, keepdims=True)
    return np.divide(adj, np.where(deg == 0, 1.0, deg), dtype=np.float32)


if TORCH_AVAILABLE:

    class PureGraphSAGELinkPredictor(nn.Module):
        """2-layer GraphSAGE (mean aggregator) + cosine/dot-product link decoder."""

        def __init__(self, in_dim: int, hidden_dim: int = 64, out_dim: int = 32, dropout: float = 0.2):
            super().__init__()
            self.lin_self1 = nn.Linear(in_dim, hidden_dim)
            self.lin_neigh1 = nn.Linear(in_dim, hidden_dim)
            self.lin_self2 = nn.Linear(hidden_dim, out_dim)
            self.lin_neigh2 = nn.Linear(hidden_dim, out_dim)
            self.dropout = nn.Dropout(dropout)

        def encode(self, x: torch.Tensor, adj_norm: torch.Tensor) -> torch.Tensor:
            neigh1 = adj_norm @ x
            h1 = F.relu(self.lin_self1(x) + self.lin_neigh1(neigh1))
            h1 = self.dropout(h1)
            neigh2 = adj_norm @ h1
            h2 = self.lin_self2(h1) + self.lin_neigh2(neigh2)
            return F.normalize(h2, p=2, dim=-1)

        def score_pairs(self, z: torch.Tensor, pairs: torch.Tensor) -> torch.Tensor:
            return (z[pairs[:, 0]] * z[pairs[:, 1]]).sum(dim=-1)


def evaluate_graphsage_link_prediction(
    G: nx.DiGraph,
    embeddings: np.ndarray,
    paper_ids: Sequence[int],
    seeds: Sequence[int] = (42, 43, 44),
    hidden_dim: int = 64,
    out_dim: int = 32,
    epochs: int = 80,
    patience: int = 12,
    lr: float = 0.01,
) -> Optional[Tuple[LinkPredictionMetrics, float]]:
    """
    Train & evaluate 2-layer pure-PyTorch GraphSAGE with train/val/test split,
    negative sampling, and early stopping on validation AUC.
    Returns (LinkPredictionMetrics(mean across seeds), auc_std) or None if torch is unavailable.
    """
    if not TORCH_AVAILABLE:
        logger.info("PyTorch not installed ([gnn] extra); skipping GraphSAGE link prediction.")
        return None

    node_list = [int(pid) for pid in paper_ids]
    idx_map = {nid: i for i, nid in enumerate(node_list)}
    edges = [(idx_map[int(u)], idx_map[int(v)]) for u, v in G.edges() if int(u) in idx_map and int(v) in idx_map and u != v]
    if len(edges) < 10:
        return None

    x_np = np.asarray(embeddings, dtype=np.float32)
    existing_set = set(edges) | {(v, u) for u, v in edges}
    all_neg = [
        (i, j)
        for i in range(len(node_list))
        for j in range(len(node_list))
        if i != j and (i, j) not in existing_set
    ]
    if len(all_neg) < 5:
        return None

    aucs, h10s, h20s = [], [], []
    for seed in seeds:
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))

        perm = rng.permutation(len(edges))
        n_test = max(1, int(round(0.2 * len(edges))))
        n_val = max(1, int(round(0.1 * len(edges))))
        if n_test + n_val >= len(edges):
            n_val = 1
            n_test = max(1, len(edges) // 5)

        test_pos = [edges[i] for i in perm[:n_test]]
        val_pos = [edges[i] for i in perm[n_test : n_test + n_val]]
        train_pos = [edges[i] for i in perm[n_test + n_val :]]

        train_G = nx.DiGraph()
        train_G.add_nodes_from(node_list)
        train_G.add_edges_from([(node_list[u], node_list[v]) for u, v in train_pos])
        adj_np = _build_adj_mean_matrix(train_G, node_list)

        neg_perm = rng.permutation(len(all_neg))
        neg_pool = [all_neg[int(i)] for i in neg_perm]
        test_neg = neg_pool[: min(len(test_pos) * 4, len(neg_pool))]
        val_neg = neg_pool[len(test_neg) : len(test_neg) + min(len(val_pos) * 4, max(1, len(neg_pool) - len(test_neg)))]
        if not val_neg:
            val_neg = test_neg

        x_t = torch.tensor(x_np, dtype=torch.float32)
        adj_t = torch.tensor(adj_np, dtype=torch.float32)

        model = PureGraphSAGELinkPredictor(x_np.shape[1], hidden_dim=hidden_dim, out_dim=out_dim)
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

        best_val_auc = -1.0
        best_state: Optional[Dict[str, torch.Tensor]] = None
        stale = 0

        val_pairs_t = torch.tensor(val_pos + val_neg, dtype=torch.long)
        val_labels = np.array([1] * len(val_pos) + [0] * len(val_neg), dtype=int)

        for _epoch in range(epochs):
            model.train()
            neg_idx = rng.choice(len(all_neg), size=len(train_pos), replace=len(all_neg) < len(train_pos))
            train_neg = [all_neg[int(i)] for i in neg_idx]

            pairs = torch.tensor(train_pos + train_neg, dtype=torch.long)
            labels = torch.tensor([1.0] * len(train_pos) + [0.0] * len(train_neg), dtype=torch.float32)

            opt.zero_grad()
            z = model.encode(x_t, adj_t)
            logits = model.score_pairs(z, pairs)
            loss = F.binary_cross_entropy_with_logits(logits, labels)
            loss.backward()
            opt.step()

            model.eval()
            with torch.no_grad():
                zv = model.encode(x_t, adj_t)
                v_scores = torch.sigmoid(model.score_pairs(zv, val_pairs_t)).cpu().numpy()
                v_auc = float(roc_auc_score(val_labels, v_scores)) if len(np.unique(val_labels)) > 1 else 0.5

            if v_auc > best_val_auc + 1e-4:
                best_val_auc = v_auc
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
                stale = 0
            else:
                stale += 1
                if stale >= patience:
                    break

        if best_state is not None:
            model.load_state_dict(best_state)

        model.eval()
        test_pairs_t = torch.tensor(test_pos + test_neg, dtype=torch.long)
        test_labels = np.array([1] * len(test_pos) + [0] * len(test_neg), dtype=int)
        with torch.no_grad():
            zt = model.encode(x_t, adj_t)
            t_scores = torch.sigmoid(model.score_pairs(zt, test_pairs_t)).cpu().numpy()

        t_auc = float(roc_auc_score(test_labels, t_scores)) if len(np.unique(test_labels)) > 1 else 0.5
        ranked = np.argsort(t_scores)[::-1]
        aucs.append(t_auc)
        h10s.append(float(test_labels[ranked[:10]].sum() / len(test_pos)))
        h20s.append(float(test_labels[ranked[:20]].sum() / len(test_pos)))

    metrics = LinkPredictionMetrics(
        method="GraphSAGE (Pure PyTorch)",
        auc=round(float(np.mean(aucs)), 4),
        hits_at_10=round(float(np.mean(h10s)), 4),
        hits_at_20=round(float(np.mean(h20s)), 4),
        num_test_edges=len(test_pos),
    )
    return metrics, round(float(np.std(aucs)), 4)
