"""
FastAPI service for citegraph, separated from the Streamlit UI.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

import config
from agents.genealogy_analyzer import GenealogySynthesizerAgent
from agents.graph_builder import GraphBuilderAgent
from agents.searcher import SearcherAgent
from core.analytics import (
    compute_bridge_papers,
    compute_disruption_index,
    compute_field_growth,
    detect_contrasting_edges,
    detect_emerging_clusters,
    detect_hybrid_communities,
    generate_reading_path,
)


class SearchResponse(BaseModel):
    query: str
    num_results: int
    papers: List[Dict[str, Any]]


def create_app(
    papers_csv: Optional[str] = None,
    edges_csv: Optional[str] = None,
    graphml_path: Optional[str] = None,
    faiss_index_path: Optional[str] = None,
    citations_csv: Optional[str] = None,
) -> FastAPI:
    """Create a FastAPI app wired to the configured corpus."""
    app = FastAPI(
        title="citegraph API",
        description="Citation network analysis, disruption metrics, reading paths, and verified paper genealogy.",
        version="0.2.0",
    )

    p_csv = papers_csv or str(config.PAPERS_CSV)
    e_csv = edges_csv or str(config.CITATION_EDGES_CSV)
    g_path = graphml_path or str(config.GRAPHML_PATH)
    f_path = faiss_index_path or str(config.FAISS_INDEX_PATH)
    c_csv = citations_csv or str(config.ALL_CITATIONS_CSV)

    state: Dict[str, Any] = {}

    def _get_graph_builder() -> GraphBuilderAgent:
        if "gb" not in state:
            state["gb"] = GraphBuilderAgent(
                papers_csv=p_csv, edges_csv=e_csv, graphml_path=g_path
            )
        return state["gb"]

    def _get_genealogy() -> GenealogySynthesizerAgent:
        if "gen" not in state:
            state["gen"] = GenealogySynthesizerAgent(
                papers_csv=p_csv,
                edges_csv=e_csv,
                graphml_path=g_path,
                citations_csv=c_csv,
            )
        return state["gen"]

    def _get_searcher() -> SearcherAgent:
        if "searcher" not in state:
            state["searcher"] = SearcherAgent(
                papers_csv=p_csv,
                model_name=config.EMBEDDING_MODEL,
                faiss_index_path=f_path,
            )
        return state["searcher"]

    @app.get("/health")
    def health() -> Dict[str, str]:
        return {"status": "ok", "service": "citegraph"}

    @app.get("/search", response_model=SearchResponse)
    def search(q: str = Query(..., min_length=1), k: int = Query(10, ge=1, le=50)):
        res = _get_searcher().execute(q, k=k)
        return SearchResponse(
            query=q,
            num_results=res.get("num_results", 0),
            papers=res.get("papers", []),
        )

    @app.get("/lineage/{paper_id}")
    def lineage(paper_id: int, depth: int = Query(3, ge=1, le=6)):
        res = _get_genealogy().execute(paper_id=paper_id, depth=depth)
        if res.get("status") != "success":
            raise HTTPException(status_code=404, detail=f"Paper {paper_id} not found")
        return res

    @app.get("/reading-path")
    def reading_path(
        topic: Optional[str] = Query(None),
        k: int = Query(8, ge=1, le=20),
    ):
        gb = _get_graph_builder()
        seed_ids: Optional[List[int]] = None
        if topic:
            search_res = _get_searcher().execute(topic, k=min(k, 10))
            seed_ids = [int(p["paper_id"]) for p in search_res.get("papers", [])]
        items = generate_reading_path(gb.graph.G, gb.graph.papers_df, seed_paper_ids=seed_ids, k=k)
        return {"topic": topic, "count": len(items), "items": [item.model_dump() for item in items]}

    @app.get("/metrics")
    def metrics():
        gb = _get_graph_builder()
        stats = gb.get_graph_stats()["stats"]
        cd_scores = compute_disruption_index(gb.graph.G)
        contrasting = detect_contrasting_edges(gb.graph.G)
        comm_map, modularity, _ = detect_hybrid_communities(gb.graph.G, gb.graph.papers_df)
        bridges = compute_bridge_papers(gb.graph.G, comm_map, gb.graph.papers_df, top_k=5)
        return {
            "stats": stats,
            "modularity": round(modularity, 4),
            "contrasting_edges_count": len(contrasting),
            "top_disruptive": sorted(cd_scores.items(), key=lambda x: x[1], reverse=True)[:5],
            "bridge_papers": bridges,
        }

    @app.get("/communities")
    def communities():
        gb = _get_graph_builder()
        comm_map, modularity, summaries = detect_hybrid_communities(gb.graph.G, gb.graph.papers_df)
        return {
            "num_communities": len(summaries),
            "modularity": round(modularity, 4),
            "communities": [s.model_dump() for s in summaries],
            "assignment": comm_map,
        }

    @app.get("/temporal")
    def temporal(recent_years: int = Query(2, ge=1, le=10)):
        gb = _get_graph_builder()
        growth = compute_field_growth(gb.graph.papers_df)
        comm_map, _, summaries = detect_hybrid_communities(gb.graph.G, gb.graph.papers_df)
        emerging = detect_emerging_clusters(
            gb.graph.papers_df, comm_map, recent_years=recent_years, summaries=summaries
        )
        return {
            "recent_years": recent_years,
            "field_growth": growth,
            "emerging_clusters": emerging,
        }

    return app


app = create_app()
