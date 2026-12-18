"""
Reproducible evaluation suite for citegraph:
  - Community alignment (NMI / ARI vs arXiv categories, Modularity)
  - Link prediction (Adamic-Adar vs Embedding Cosine vs Hybrid AUC & Hits@k)
  - Retrieval Recall@k on a labeled query set
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
import pandas as pd

from core.analytics import (
    compute_community_alignment,
    detect_hybrid_communities,
    evaluate_link_prediction,
)
from core.schemas import EvalMetrics


def evaluate_retrieval_recall(
    retriever,
    labeled_queries: List[Tuple[str, List[int]]],
    k_values: Tuple[int, int] = (5, 10),
) -> Dict[int, float]:
    """Compute Recall@k over a list of (query, relevant_paper_ids)."""
    if not labeled_queries or retriever is None:
        return {k: 0.0 for k in k_values}

    max_k = max(k_values)
    recalls: Dict[int, List[float]] = {k: [] for k in k_values}

    for query, relevant_ids in labeled_queries:
        if not relevant_ids:
            continue
        rel_set = set(int(pid) for pid in relevant_ids)
        results = retriever.search(query, k=max_k)
        retrieved_ids = [int(r["paper_id"]) for r in results]
        for k in k_values:
            hits = len(rel_set & set(retrieved_ids[:k]))
            recalls[k].append(hits / len(rel_set))

    return {
        k: round(float(np.mean(vals)), 4) if vals else 0.0
        for k, vals in recalls.items()
    }


def run_evaluation_suite(
    G: nx.DiGraph,
    papers_df: pd.DataFrame,
    embeddings: Optional[np.ndarray] = None,
    retriever=None,
    labeled_queries: Optional[List[Tuple[str, List[int]]]] = None,
) -> EvalMetrics:
    """Run community, link-prediction, and retrieval evaluations."""
    comm_map, modularity, _ = detect_hybrid_communities(G, papers_df, embeddings=embeddings)
    nmi, ari = compute_community_alignment(comm_map, papers_df)

    paper_ids = [int(pid) for pid in papers_df["paper_id"].tolist()] if not papers_df.empty else []
    lp_metrics = evaluate_link_prediction(
        G,
        embeddings=embeddings,
        paper_ids=paper_ids,
        test_ratio=0.2,
    )

    recalls = evaluate_retrieval_recall(retriever, labeled_queries or []) if retriever else {}

    return EvalMetrics(
        community_nmi=nmi,
        community_ari=ari,
        community_modularity=round(modularity, 4),
        retrieval_recall_at_5=recalls.get(5),
        retrieval_recall_at_10=recalls.get(10),
        link_prediction=lp_metrics,
    )


def format_ablation_markdown(metrics: EvalMetrics) -> str:
    """Format link-prediction ablation metrics as a Markdown table."""
    lines = [
        "| Method | Modality | ROC-AUC | Hits@10 | Hits@20 | Test Edges |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for lp in metrics.link_prediction:
        modality = (
            "Graph-only" if "Graph-only" in lp.method or "Adamic" in lp.method
            else ("Text-only" if "Text" in lp.method or "Cosine" in lp.method else "Graph + Text")
        )
        lines.append(
            f"| {lp.method} | {modality} | {lp.auc:.4f} | {lp.hits_at_10:.4f} | {lp.hits_at_20:.4f} | {lp.num_test_edges} |"
        )
    return "\n".join(lines)
