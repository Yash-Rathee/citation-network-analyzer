import argparse

import numpy as np
import pandas as pd
import pytest

import cli
from agents.genealogy_analyzer import GenealogySynthesizerAgent
from agents.graph_builder import GraphBuilderAgent
from agents.visualizer import VisualizerAgent
from core.retrieval import PaperRetriever
from core.utils import load_papers, read_papers_csv

IDS = ["2404.16130", "2301.12340", "1409.0473"]


class DummyEncoder:
    def encode(self, texts, show_progress_bar=False):
        return np.ones((len(texts), 3), dtype=np.float32)


@pytest.fixture
def paper_files(tmp_path):
    papers = tmp_path / "papers.csv"
    edges = tmp_path / "citation_edges.csv"
    pd.DataFrame(
        {
            "paper_id": [1, 2, 3],
            "arxiv_id": IDS,
            "title": ["First", "Second", "Third"],
            "authors": ["A", "B", "C"],
            "published": ["2024-01-01"] * 3,
            "summary": ["Summary"] * 3,
            "categories": ["cs.CL"] * 3,
        }
    ).to_csv(papers, index=False)
    pd.DataFrame({"source": [1], "target": [2]}).to_csv(edges, index=False)
    return papers, edges, tmp_path / "network.graphml"


def test_all_paper_loaders_preserve_arxiv_ids(paper_files, tmp_path):
    papers, edges, graphml = paper_files
    args = {"papers_csv": str(papers), "edges_csv": str(edges), "graphml_path": str(graphml)}
    builder = GraphBuilderAgent(**args)
    genealogy = GenealogySynthesizerAgent(**args, citations_csv=str(tmp_path / "missing.csv"))
    visualizer = VisualizerAgent(**args, metrics_csv=str(tmp_path / "missing.csv"))
    retriever = PaperRetriever(
        papers_csv=str(papers), faiss_index_path=str(tmp_path / "faiss.index"), embedding_model=DummyEncoder()
    )
    for frame in (
        read_papers_csv(papers),
        load_papers(papers),
        builder.graph.papers_df,
        genealogy.papers_df,
        visualizer.papers_df,
        retriever.papers_df,
    ):
        assert frame["arxiv_id"].tolist() == IDS
        assert all(isinstance(value, str) for value in frame["arxiv_id"])
    assert [builder.graph.G.nodes[i]["arxiv_id"] for i in (1, 2, 3)] == IDS


@pytest.mark.parametrize("command", ["cmd_analyze", "cmd_eval", "cmd_eval_embeddings", "cmd_ablation", "cmd_temporal"])
def test_cli_uses_string_reader(command, paper_files, monkeypatch):
    papers, _, _ = paper_files
    seen = []

    class Loaded(Exception):
        pass

    def capture(path):
        seen.extend(read_papers_csv(path)["arxiv_id"].tolist())
        raise Loaded

    monkeypatch.setattr(cli, "read_papers_csv", capture)
    with pytest.raises(Loaded):
        getattr(cli, command)(argparse.Namespace(data_dir=str(papers.parent)))
    assert seen == IDS
