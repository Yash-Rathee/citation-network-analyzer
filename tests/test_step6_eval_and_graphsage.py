import networkx as nx
import numpy as np
import pandas as pd

from core.graphsage import TORCH_AVAILABLE, evaluate_graphsage_link_prediction
from eval.benchmark import (
    run_modality_ablation,
    sample_edges_for_annotation,
    score_annotated_edges,
    wilson_interval,
)


def test_sample_and_score_edges_wilson(tmp_path):
    papers_csv = tmp_path / "papers.csv"
    edges_csv = tmp_path / "edges.csv"
    pd.DataFrame([
        {"paper_id": i, "arxiv_id": f"2401.000{i}", "title": f"Paper {i}"}
        for i in range(1, 5)
    ]).to_csv(papers_csv, index=False)
    pd.DataFrame([
        {"source": 1, "target": 2, "citation_sentence": "S1", "primary_intent": "methodology"},
        {"source": 2, "target": 3, "citation_sentence": "S2", "primary_intent": "background"},
        {"source": 3, "target": 4, "citation_sentence": "S3", "primary_intent": "result"},
    ]).to_csv(edges_csv, index=False)

    out_csv = tmp_path / "sample.csv"
    sample_edges_for_annotation(str(papers_csv), str(edges_csv), out_csv=str(out_csv), n=50, seed=42)
    df = pd.read_csv(out_csv)
    assert len(df) == 3
    assert df["correct"].isna().all()

    # Fill annotations in a copy and score with Wilson CI
    df["correct"] = [1, 1, 0]
    ann_csv = tmp_path / "annotated.csv"
    df.to_csv(ann_csv, index=False)
    scored = score_annotated_edges(str(ann_csv))
    p, lo, hi = wilson_interval(2, 3)
    assert scored["precision"] == p
    assert scored["wilson_ci95_low"] == lo
    assert scored["wilson_ci95_high"] == hi


def test_graphsage_and_ablation_on_toy_graph(tmp_path):
    G = nx.DiGraph()
    G.add_edges_from([
        (2, 1), (3, 1), (3, 2), (4, 1), (4, 2), (4, 3),
        (5, 3), (5, 4), (6, 4), (6, 5), (7, 5), (7, 6),
        (8, 6), (8, 7),
    ])
    papers_df = pd.DataFrame([
        {
            "paper_id": i,
            "arxiv_id": f"200{i}.00001",
            "title": f"Paper {i}",
            "summary": f"Summary {i}",
            "categories": "cs.CL" if i <= 4 else "cs.LG",
        }
        for i in range(1, 9)
    ])
    rng = np.random.default_rng(42)
    emb = rng.normal(size=(8, 16)).astype(np.float32)

    if TORCH_AVAILABLE:
        res = evaluate_graphsage_link_prediction(
            G, embeddings=emb, paper_ids=list(range(1, 9)), seeds=(42, 43), epochs=15
        )
        assert res is not None
        gs_metrics, gs_std = res
        assert 0.0 <= gs_metrics.auc <= 1.0
        assert gs_std >= 0.0

    ablation_md = tmp_path / "ablation.md"
    ablation = run_modality_ablation(G, papers_df, emb, out_md=str(ablation_md), seeds=(42, 43))
    assert ablation_md.exists()
    assert "Adamic-Adar (Graph)" in ablation["link_prediction"]
    assert "Hybrid (Graph + Text)" in ablation["link_prediction"]
