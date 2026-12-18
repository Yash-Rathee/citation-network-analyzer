from pathlib import Path

from agents.citation_extractor import CitationExtractorAgent
from agents.genealogy_analyzer import GenealogySynthesizerAgent
from agents.graph_builder import GraphBuilderAgent
from agents.orchestrator import CitationWorkflowOrchestrator
from agents.planner import PlannerAgent
from agents.visualizer import VisualizerAgent
from core.utils import read_papers_csv


class StubSearcher:
    def __init__(self, papers):
        self._papers = papers

    def execute(self, query: str, k: int = 10):
        return {
            "agent": "searcher",
            "query": query,
            "num_results": min(k, len(self._papers)),
            "papers": self._papers[:k],
            "status": "success",
        }


def _make_orchestrator(sample_corpus):
    papers = read_papers_csv(sample_corpus["papers_csv"]).to_dict("records")
    return CitationWorkflowOrchestrator(
        planner=PlannerAgent(),
        searcher=StubSearcher(papers),
        citation_extractor=CitationExtractorAgent(),
        graph_builder=GraphBuilderAgent(
            papers_csv=sample_corpus["papers_csv"],
            edges_csv=sample_corpus["edges_csv"],
            graphml_path=sample_corpus["graphml_path"],
        ),
        genealogy_analyzer=GenealogySynthesizerAgent(
            papers_csv=sample_corpus["papers_csv"],
            edges_csv=sample_corpus["edges_csv"],
            graphml_path=sample_corpus["graphml_path"],
            citations_csv=sample_corpus["citations_csv"],
        ),
        visualizer=VisualizerAgent(
            papers_csv=sample_corpus["papers_csv"],
            edges_csv=sample_corpus["edges_csv"],
            graphml_path=sample_corpus["graphml_path"],
        ),
    )


def test_langgraph_routes_by_planner_strategy(sample_corpus):
    orchestrator = _make_orchestrator(sample_corpus)

    # Search strategy
    res_search = orchestrator.run("transformer attention", top_k=3)
    assert res_search["strategy"] == "search"
    assert res_search["execution_trace"] == [
        "planner", "searcher", "citation_extractor", "graph_builder", "visualizer"
    ]
    assert res_search["search_result"]["status"] == "success"
    assert res_search["citation_result"]["status"] == "success"
    assert res_search["visualizer_result"]["status"] == "success"

    # Genealogy strategy
    res_gen = orchestrator.run("trace genealogy of transformer", top_k=3, paper_id=1)
    assert res_gen["strategy"] == "genealogy"
    assert res_gen["execution_trace"] == [
        "planner", "searcher", "genealogy_analyzer", "visualizer"
    ]
    assert res_gen["genealogy_result"]["status"] == "success"
    assert "verification" in res_gen["genealogy_result"]

    # Community strategy without visualization metadata flag
    res_comm = orchestrator.run("detect research community without graph")
    assert res_comm["strategy"] == "community"
    assert res_comm["execution_trace"] == ["planner", "graph_builder"]
    assert res_comm["graph_result"]["status"] == "success"


def test_app_uses_langgraph_orchestrator():
    app_text = (Path(__file__).resolve().parent.parent / "src" / "app.py").read_text(encoding="utf-8")
    assert "CitationWorkflowOrchestrator" in app_text
    assert "agents['orchestrator'].run(" in app_text
