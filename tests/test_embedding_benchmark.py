import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from core.graph import CitationGraph
from core.retrieval import PaperRetriever
from eval.embedding_benchmark import (
    build_proxy_queries,
    load_labeled_queries,
    load_model_registry,
    run_embedding_benchmark,
    select_best_embedding_model,
)

PREBUILT = Path(__file__).resolve().parent.parent / "data" / "prebuilt"


class _MockEncoder:
    def __init__(self, dim: int):
        self.dim = dim

    def encode(self, texts, batch_size=32, show_progress_bar=False):
        rng = np.random.default_rng(7)
        vecs = []
        for t in texts:
            seed = sum(ord(ch) for ch in str(t)) % 997
            r = np.random.default_rng(seed)
            v = r.normal(size=self.dim).astype(np.float32) + 0.01 * rng.normal(size=self.dim).astype(np.float32)
            vecs.append(v)
        return np.vstack(vecs)


def test_registry_and_labeled_template_exclusion(tmp_path):
    registry = load_model_registry("configs/embedding_models.yaml")
    names = [m["name"] for m in registry]
    assert "all-MiniLM-L6-v2" in names
    assert "allenai/specter2_base" in names
    assert "BAAI/bge-small-en-v1.5" in names
    assert "intfloat/e5-small-v2" in names
    assert "thenlper/gte-small" in names
    assert "sentence-transformers/all-mpnet-base-v2" in names

    # Example rows in data/eval/labeled_queries.json must be excluded
    papers_df = pd.read_csv(PREBUILT / "papers.csv", dtype={"arxiv_id": str})
    assert load_labeled_queries("data/eval/labeled_queries.json", papers_df=papers_df) == []

    # Non-example rows are loaded properly
    custom = tmp_path / "labeled.json"
    custom.write_text(
        json.dumps(
            {
                "queries": [
                    {"example": True, "query": "ignored", "relevant_arxiv_ids": ["1706.03762"]},
                    {"example": False, "query": "transformer attention", "relevant_arxiv_ids": ["1706.03762"]},
                ]
            }
        ),
        encoding="utf-8",
    )
    loaded = load_labeled_queries(str(custom), papers_df=papers_df)
    assert len(loaded) == 1
    assert loaded[0][1] == [2]


def test_retriever_model_and_dimension_guard(sample_corpus):
    idx_path = sample_corpus["faiss_path"]
    PaperRetriever(
        papers_csv=sample_corpus["papers_csv"],
        model_name="model-a",
        faiss_index_path=idx_path,
        embedding_model=_MockEncoder(16),
    )

    with pytest.raises(ValueError, match="model mismatch"):
        PaperRetriever(
            papers_csv=sample_corpus["papers_csv"],
            model_name="model-b",
            faiss_index_path=idx_path,
            embedding_model=_MockEncoder(16),
        )


def test_selection_rule_refuses_small_corpus_and_selects_on_large():
    rows = [
        {"model": "small-m", "approx_params_m": 22.7, "dim": 384, "throughput_pps": 200.0, "primary_score_mean": 0.78, "primary_score_std": 0.03},
        {"model": "large-m", "approx_params_m": 110.0, "dim": 768, "throughput_pps": 80.0, "primary_score_mean": 0.80, "primary_score_std": 0.03},
    ]
    small_dec = select_best_embedding_model(rows, num_papers=16)
    assert small_dec["provisional"] is True
    assert small_dec["selected_model"] is None
    assert "insufficient data" in small_dec["reason"]

    large_dec = select_best_embedding_model(rows, num_papers=600)
    assert large_dec["provisional"] is False
    assert large_dec["selected_model"] == "small-m"


def test_run_embedding_benchmark_mocked(tmp_path):
    papers_df = pd.read_csv(PREBUILT / "papers.csv", dtype={"arxiv_id": str})
    cg = CitationGraph(
        papers_csv=str(PREBUILT / "papers.csv"),
        edges_csv=str(PREBUILT / "citation_edges.csv"),
        graphml_path=str(tmp_path / "g.graphml"),
    )
    proxy = build_proxy_queries(cg.G, papers_df)
    assert all(pid not in rel for pid, _, rel in proxy)

    specs = load_model_registry("configs/embedding_models.yaml")[:2]
    out_dir = tmp_path / "out"
    payload = run_embedding_benchmark(
        papers_df,
        cg.G,
        specs,
        out_dir=str(out_dir),
        cache_dir=str(tmp_path / "cache"),
        index_dir=str(tmp_path / "faiss"),
        seeds=(42, 43, 44),
        encoder_loader=lambda s: (_MockEncoder(int(s["dim"])), s["hf_id"], 1_000_000),
    )

    assert payload["decision"]["provisional"] is True
    assert (out_dir / "results.json").exists()
    assert (out_dir / "results.csv").exists()
    assert (out_dir / "results.md").exists()
    assert (out_dir / "comparison.png").exists()
