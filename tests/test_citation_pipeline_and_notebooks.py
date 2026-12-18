from pathlib import Path

import nbformat
import pandas as pd
import pytest

from core.graph import CitationGraph

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_citation_graph_reload_and_metrics(sample_corpus):
    # First build creates GraphML
    g1 = CitationGraph(
        papers_csv=sample_corpus["papers_csv"],
        edges_csv=sample_corpus["edges_csv"],
        graphml_path=sample_corpus["graphml_path"],
    )
    assert g1.get_graph_stats()["num_edges"] == 4

    # Second load reads GraphML and must still preserve integer node IDs
    g2 = CitationGraph(
        papers_csv=sample_corpus["papers_csv"],
        edges_csv=sample_corpus["edges_csv"],
        graphml_path=sample_corpus["graphml_path"],
    )
    genealogy = g2.trace_genealogy(1, depth=2)
    assert genealogy is not None
    assert 4 in genealogy["ancestors"]
    assert 2 in genealogy["descendants"]


def test_notebooks_stripped_and_no_fallbacks():
    notebooks_dir = PROJECT_ROOT / "notebooks"
    for nb_path in sorted(notebooks_dir.glob("*.ipynb")):
        nb = nbformat.read(nb_path, as_version=4)
        for cell in nb.cells:
            if cell.cell_type == "code":
                assert cell.get("outputs", []) == [], f"{nb_path.name} still has cell outputs"
                assert cell.get("execution_count") is None, f"{nb_path.name} still has execution_count"
            assert "C:\\Users\\yashh" not in cell.get("source", ""), f"{nb_path.name} leaks local path"

    nb1_text = "\n".join(c.source for c in nbformat.read(notebooks_dir / "01_data_prep.ipynb", as_version=4).cells)
    assert "SubmittedDate" not in nb1_text
    assert "SortCriterion.Relevance" in nb1_text

    nb2_text = "\n".join(c.source for c in nbformat.read(notebooks_dir / "02_citation_extraction.ipynb", as_version=4).cells)
    assert "random.randint" not in nb2_text
    assert '"Synthetic"' not in nb2_text


def test_notebook_02_stops_with_error_when_no_real_edges(tmp_path, monkeypatch):
    # Create two unrelated papers with zero citations
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    pd.DataFrame([
        {
            "paper_id": 1,
            "arxiv_id": "2401.00001",
            "title": "Paper One",
            "authors": "Alice Smith",
            "published": "2024-01-01",
            "summary": "This abstract has no citations at all.",
            "categories": "cs.AI",
            "url": "https://arxiv.org/abs/2401.00001",
        },
        {
            "paper_id": 2,
            "arxiv_id": "2401.00002",
            "title": "Paper Two",
            "authors": "Bob Jones",
            "published": "2024-01-02",
            "summary": "Another abstract without any references.",
            "categories": "cs.LG",
            "url": "https://arxiv.org/abs/2401.00002",
        },
    ]).to_csv(data_dir / "papers.csv", index=False)

    monkeypatch.chdir(tmp_path)
    nb2 = nbformat.read(PROJECT_ROOT / "notebooks" / "02_citation_extraction.ipynb", as_version=4)
    code = "\n\n".join(c.source for c in nb2.cells if c.cell_type == "code")

    with pytest.raises(ValueError, match="No real citation edges"):
        exec(compile(code, "02_citation_extraction.ipynb", "exec"), {})
