import networkx as nx
import numpy as np
import pandas as pd

from core.analytics import (
    compute_bridge_papers,
    compute_disruption_index,
    compute_intent_weighted_pagerank,
    detect_contrasting_edges,
    detect_hybrid_communities,
    evaluate_link_prediction,
    generate_reading_path,
)
from eval.benchmark import format_ablation_markdown, run_evaluation_suite


def test_disruption_index_on_toy_graph():
    """
    Toy graph (u -> v means u cites v):
      - Focal paper 1 cites reference 0.
      - Papers 2 and 3 cite 1 ONLY (n_i = 2).
      - Papers 4 and 5 cite 0 without citing 1 (n_k = 2).
      => CD(1) = (2 - 0) / (2 + 0 + 2) = 0.5
      - Focal paper 4 cites 0; paper 5 cites both 4 and 0 (n_j = 1),
        and papers 1 cites 0 without citing 4 (n_k = 1) => CD(4) < 0.
    """
    G = nx.DiGraph()
    G.add_edges_from([(1, 0), (2, 1), (3, 1), (4, 0), (5, 4), (5, 0)])
    cd = compute_disruption_index(G)
    assert cd[1] == 0.5
    assert cd[4] < 0.0


def test_intent_weighted_pagerank_and_contrasting_edges():
    G = nx.DiGraph()
    G.add_edge(2, 1, weight=3.0, citation_sentence="However, prior work fails on long contexts.")
    G.add_edge(3, 1, weight=1.0, citation_sentence="Following Vaswani (2017), we use attention.")
    G.add_edge(3, 4, weight=1.0, citation_sentence="Background reference.")

    pr = compute_intent_weighted_pagerank(G)
    assert pr[1] > pr[4]

    contrasting = detect_contrasting_edges(G)
    assert len(contrasting) == 1
    assert contrasting[0]["source"] == 2
    assert contrasting[0]["target"] == 1
    assert contrasting[0]["detector"] == "lexical"

    # Mocked NLI pipeline test (no model download)
    def mock_nli(text):
        return [{"label": "CONTRADICTION", "score": 0.91}]

    G2 = nx.DiGraph()
    G2.add_edge(2, 1, weight=1.0, citation_sentence="We observe different scaling behavior.")
    nli_contrasting = detect_contrasting_edges(G2, nli_pipeline=mock_nli)
    assert len(nli_contrasting) == 1
    assert nli_contrasting[0]["detector"] == "nli"
    assert nli_contrasting[0]["nli_score"] == 0.91


def test_hybrid_communities_bridges_and_reading_path():
    # Two cliques connected by bridge node 3
    G = nx.DiGraph()
    G.add_edges_from([
        (2, 1), (3, 1), (3, 2),
        (4, 3), (5, 4), (6, 4), (6, 5),
    ])
    papers_df = pd.DataFrame([
        {"paper_id": 1, "title": "Attention Foundation", "authors": "A", "published": "2017-01-01", "summary": "self-attention transformer encoder", "categories": "cs.CL"},
        {"paper_id": 2, "title": "BERT Pretraining", "authors": "B", "published": "2018-01-01", "summary": "bidirectional transformer masked language", "categories": "cs.CL"},
        {"paper_id": 3, "title": "Dense Passage Retrieval", "authors": "C", "published": "2020-01-01", "summary": "bert dual encoder dense retrieval", "categories": "cs.IR"},
        {"paper_id": 4, "title": "RAG Generation", "authors": "D", "published": "2020-05-01", "summary": "retrieval augmented generation wikipedia", "categories": "cs.CL"},
        {"paper_id": 5, "title": "Self-RAG Critique", "authors": "E", "published": "2023-10-01", "summary": "adaptive retrieval reflection tokens", "categories": "cs.CL"},
        {"paper_id": 6, "title": "GraphRAG Communities", "authors": "F", "published": "2024-04-01", "summary": "graph retrieval community summaries", "categories": "cs.IR"},
    ])
    embeddings = np.array([
        [1.0, 0.0, 0.0],
        [0.95, 0.1, 0.0],
        [0.6, 0.6, 0.0],
        [0.1, 0.95, 0.1],
        [0.0, 0.9, 0.2],
        [0.0, 0.85, 0.3],
    ], dtype=np.float32)

    comm_map, modularity, summaries = detect_hybrid_communities(G, papers_df, embeddings=embeddings)
    assert len(comm_map) == 6
    assert len(summaries) >= 2
    assert all(s.label for s in summaries)

    bridges = compute_bridge_papers(G, comm_map, papers_df, top_k=3)
    assert len(bridges) > 0

    path = generate_reading_path(G, papers_df, k=6)
    assert len(path) == 6
    # Foundational paper 1 (2017) must appear before paper 5/6
    pos = {item.paper_id: item.step for item in path}
    assert pos[1] < pos[6]


def test_link_prediction_and_eval_suite():
    G = nx.DiGraph()
    G.add_edges_from([
        (2, 1), (3, 1), (3, 2), (4, 1), (4, 2),
        (5, 3), (5, 4), (6, 4), (6, 5), (7, 5), (7, 6),
    ])
    papers_df = pd.DataFrame([
        {"paper_id": i, "title": f"Paper {i}", "authors": "A", "published": f"202{i%5}-01-01", "summary": f"topic {i%2}", "categories": f"cs.{'CL' if i < 4 else 'LG'}"}
        for i in range(1, 8)
    ])
    embeddings = np.array([
        [1.0, 0.0] if i < 4 else [0.0, 1.0] for i in range(1, 8)
    ], dtype=np.float32)

    lp = evaluate_link_prediction(G, embeddings=embeddings, paper_ids=list(range(1, 8)), test_ratio=0.2)
    assert len(lp) == 3
    assert all(0.0 <= m.auc <= 1.0 for m in lp)

    metrics = run_evaluation_suite(G, papers_df, embeddings=embeddings)
    md = format_ablation_markdown(metrics)
    assert "ROC-AUC" in md
    assert "Hybrid" in md
