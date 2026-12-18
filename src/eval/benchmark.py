"""
Reproducible evaluation suite for citegraph:
  - Community alignment (NMI / ARI vs arXiv categories, Modularity)
  - Link prediction (Adamic-Adar vs Embedding Cosine vs Hybrid AUC & Hits@k)
  - Retrieval Recall@k on a labeled query set
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import networkx as nx
import numpy as np
import pandas as pd

from core.analytics import (
    compute_community_alignment,
    detect_hybrid_communities,
    evaluate_link_prediction,
)
from core.graphsage import evaluate_graphsage_link_prediction
from core.schemas import EvalMetrics
from core.utils import read_papers_csv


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

    n_papers = len(papers_df)
    n_edges = G.number_of_edges()
    meaningful = n_papers >= 200 and n_edges >= 100
    warning = (
        None
        if meaningful
        else (
            f"Corpus has {n_papers} papers and {n_edges} edges (< 200 papers or < 100 edges); "
            "evaluation metrics are NOT statistically meaningful."
        )
    )

    return EvalMetrics(
        meaningful=meaningful,
        warning=warning,
        num_papers=n_papers,
        num_edges=n_edges,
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


def sample_edges_for_annotation(
    papers_csv: str,
    edges_csv: str,
    out_csv: str = "results/edge_annotation_sample.csv",
    n: int = 50,
    seed: int = 42,
) -> Path:
    """Sample n citation edges for manual precision annotation (leaves `correct` blank)."""
    papers_df = read_papers_csv(papers_csv)
    edges_df = pd.read_csv(edges_csv)
    title_map = dict(zip(papers_df["paper_id"].astype(int), papers_df["title"].astype(str)))

    sample_n = min(n, len(edges_df))
    sampled = edges_df.sample(n=sample_n, random_state=seed).reset_index(drop=True)
    rows = []
    for _, row in sampled.iterrows():
        src = int(row["source"])
        tgt = int(row["target"])
        rows.append(
            {
                "source": src,
                "target": tgt,
                "source_title": title_map.get(src, ""),
                "target_title": title_map.get(tgt, ""),
                "citation_sentence": "" if pd.isna(row.get("citation_sentence")) else str(row.get("citation_sentence")),
                "intent": "" if pd.isna(row.get("primary_intent")) else str(row.get("primary_intent")),
                "correct": "",
            }
        )
    out_path = Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_path, index=False)
    return out_path


def wilson_interval(successes: int, total: int, z: float = 1.96) -> Tuple[float, float, float]:
    """Compute proportion and Wilson 95% confidence interval."""
    if total <= 0:
        return 0.0, 0.0, 0.0
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return round(p, 4), round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)


def score_annotated_edges(annotated_csv: str) -> Dict[str, object]:
    """Score a manually annotated edge sample CSV with Wilson 95% CI."""
    df = pd.read_csv(annotated_csv)
    if "correct" not in df.columns:
        raise ValueError("Annotated CSV must contain a 'correct' column (1/0 or true/false).")

    valid = df[df["correct"].notna() & (df["correct"].astype(str).str.strip() != "")].copy()
    if len(valid) == 0:
        raise ValueError("No annotated rows found in 'correct' column.")

    truthy = {"1", "true", "yes", "y", "correct"}
    labels = valid["correct"].astype(str).str.strip().str.lower().isin(truthy)
    successes = int(labels.sum())
    total = int(len(labels))
    precision, ci_low, ci_high = wilson_interval(successes, total)
    return {
        "annotated": total,
        "correct": successes,
        "precision": precision,
        "wilson_ci95_low": ci_low,
        "wilson_ci95_high": ci_high,
    }


def run_modality_ablation(
    G: nx.DiGraph,
    papers_df: pd.DataFrame,
    embeddings: np.ndarray,
    out_md: str = "results/ablation.md",
    seeds: Sequence[int] = tuple(range(42, 47)),
) -> Dict[str, object]:
    """
    Multi-seed ablation comparing Graph-only vs Text-only vs Hybrid (plus optional GraphSAGE)
    for link prediction and community quality.
    """
    paper_ids = [int(pid) for pid in papers_df["paper_id"].tolist()]
    by_method: Dict[str, List[float]] = {}
    h10_by_method: Dict[str, List[float]] = {}

    for seed in seeds:
        lp_list = evaluate_link_prediction(G, embeddings=embeddings, paper_ids=paper_ids, test_ratio=0.2, seed=int(seed))
        for item in lp_list:
            by_method.setdefault(item.method, []).append(item.auc)
            h10_by_method.setdefault(item.method, []).append(item.hits_at_10)

    gs_res = evaluate_graphsage_link_prediction(G, embeddings=embeddings, paper_ids=paper_ids, seeds=seeds)
    if gs_res is not None:
        gs_metrics, gs_std = gs_res
    else:
        gs_metrics, gs_std = None, 0.0

    # Community quality ablation: Graph-only vs Hybrid (Graph + Text)
    _, mod_graph, _ = detect_hybrid_communities(G, papers_df, embeddings=None)
    comm_graph, _, _ = detect_hybrid_communities(G, papers_df, embeddings=None)
    nmi_graph, ari_graph = compute_community_alignment(comm_graph, papers_df)

    comm_hyb, mod_hyb, _ = detect_hybrid_communities(G, papers_df, embeddings=embeddings)
    nmi_hyb, ari_hyb = compute_community_alignment(comm_hyb, papers_df)

    lines = [
        "# Modality Ablation: Graph-Only vs Text-Only vs Hybrid",
        "",
        f"Corpus: {len(papers_df)} papers, {G.number_of_edges()} edges | Seeds: {len(seeds)}",
        "",
        "## Link Prediction (mean ± std across seeds)",
        "",
        "| Method | Modality | ROC-AUC (mean ± std) | Hits@10 (mean) |",
        "|---|---|---:|---:|",
    ]
    for method, aucs in by_method.items():
        modality = (
            "Graph-only" if "Adamic" in method
            else ("Text-only" if "Cosine" in method else "Graph + Text")
        )
        lines.append(
            f"| {method} | {modality} | {np.mean(aucs):.4f} ± {np.std(aucs):.4f} | "
            f"{np.mean(h10_by_method[method]):.4f} |"
        )
    if gs_metrics is not None:
        lines.append(
            f"| {gs_metrics.method} | Graph + Text (GNN) | {gs_metrics.auc:.4f} ± {gs_std:.4f} | {gs_metrics.hits_at_10:.4f} |"
        )

    lines.extend([
        "",
        "## Community Quality",
        "",
        "| Modality | Modularity | NMI vs arXiv | ARI vs arXiv |",
        "|---|---:|---:|---:|",
        f"| Graph-only (citations) | {mod_graph:.4f} | {nmi_graph if nmi_graph is not None else 'N/A'} | {ari_graph if ari_graph is not None else 'N/A'} |",
        f"| Hybrid (citations + embeddings) | {mod_hyb:.4f} | {nmi_hyb if nmi_hyb is not None else 'N/A'} | {ari_hyb if ari_hyb is not None else 'N/A'} |",
    ])

    out_path = Path(out_md)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return {
        "link_prediction": {m: (round(float(np.mean(v)), 4), round(float(np.std(v)), 4)) for m, v in by_method.items()},
        "graphsage": gs_metrics.model_dump() if gs_metrics else None,
        "community_graph_modularity": round(mod_graph, 4),
        "community_hybrid_modularity": round(mod_hyb, 4),
    }
