"""
MCP server exposing citegraph tools:
  - trace_lineage
  - reading_path
  - search_papers
  - disruption_metrics
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from mcp.server.fastmcp import FastMCP

import config
from agents.genealogy_analyzer import GenealogySynthesizerAgent
from agents.graph_builder import GraphBuilderAgent
from agents.searcher import SearcherAgent
from core.analytics import (
    compute_bridge_papers,
    compute_disruption_index,
    detect_hybrid_communities,
    generate_reading_path,
)


def trace_lineage(
    paper_id: int,
    depth: int = 3,
    papers_csv: Optional[str] = None,
    edges_csv: Optional[str] = None,
    graphml_path: Optional[str] = None,
    citations_csv: Optional[str] = None,
) -> Dict[str, Any]:
    """Trace verified citation lineage (ancestors, descendants, narrative, and AURA verification)."""
    agent = GenealogySynthesizerAgent(
        papers_csv=papers_csv or str(config.PAPERS_CSV),
        edges_csv=edges_csv or str(config.CITATION_EDGES_CSV),
        graphml_path=graphml_path or str(config.GRAPHML_PATH),
        citations_csv=citations_csv or str(config.ALL_CITATIONS_CSV),
    )
    return agent.execute(paper_id=paper_id, depth=depth)


def reading_path(
    topic: Optional[str] = None,
    k: int = 8,
    papers_csv: Optional[str] = None,
    edges_csv: Optional[str] = None,
    graphml_path: Optional[str] = None,
    faiss_index_path: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Generate a topological + PageRank + betweenness ordered reading path."""
    p_csv = papers_csv or str(config.PAPERS_CSV)
    e_csv = edges_csv or str(config.CITATION_EDGES_CSV)
    g_path = graphml_path or str(config.GRAPHML_PATH)
    f_path = faiss_index_path or str(config.FAISS_INDEX_PATH)

    gb = GraphBuilderAgent(papers_csv=p_csv, edges_csv=e_csv, graphml_path=g_path)
    seed_ids: Optional[List[int]] = None
    if topic:
        searcher = SearcherAgent(
            papers_csv=p_csv,
            model_name=config.EMBEDDING_MODEL,
            faiss_index_path=f_path,
        )
        res = searcher.execute(topic, k=min(k, 10))
        seed_ids = [int(p["paper_id"]) for p in res.get("papers", [])]

    items = generate_reading_path(gb.graph.G, gb.graph.papers_df, seed_paper_ids=seed_ids, k=k)
    return [item.model_dump() for item in items]


def build_mcp_server() -> FastMCP:
    """Create and configure the FastMCP server."""
    mcp = FastMCP("citegraph")

    @mcp.tool(name="trace_lineage")
    def mcp_trace_lineage(paper_id: int, depth: int = 3) -> Dict[str, Any]:
        """Trace the citation genealogy and AURA-verified narrative for a paper ID."""
        return trace_lineage(paper_id=paper_id, depth=depth)

    @mcp.tool(name="reading_path")
    def mcp_reading_path(topic: str = "", k: int = 8) -> List[Dict[str, Any]]:
        """Generate an ordered foundational-to-recent reading path for a topic."""
        return reading_path(topic=topic or None, k=k)

    @mcp.tool(name="search_papers")
    def mcp_search_papers(query: str, k: int = 5) -> Dict[str, Any]:
        """Semantic cosine-similarity search over the indexed paper corpus."""
        searcher = SearcherAgent(
            papers_csv=str(config.PAPERS_CSV),
            model_name=config.EMBEDDING_MODEL,
            faiss_index_path=str(config.FAISS_INDEX_PATH),
        )
        return searcher.execute(query, k=k)

    @mcp.tool(name="disruption_metrics")
    def mcp_disruption_metrics(top_k: int = 5) -> Dict[str, Any]:
        """Return top disruptive papers (CD index) and cross-community bridge papers."""
        gb = GraphBuilderAgent(
            papers_csv=str(config.PAPERS_CSV),
            edges_csv=str(config.CITATION_EDGES_CSV),
            graphml_path=str(config.GRAPHML_PATH),
        )
        cd = compute_disruption_index(gb.graph.G)
        comm_map, modularity, _ = detect_hybrid_communities(gb.graph.G, gb.graph.papers_df)
        bridges = compute_bridge_papers(gb.graph.G, comm_map, gb.graph.papers_df, top_k=top_k)
        return {
            "modularity": round(modularity, 4),
            "top_disruptive": sorted(cd.items(), key=lambda x: x[1], reverse=True)[:top_k],
            "bridge_papers": bridges,
        }

    return mcp


if __name__ == "__main__":
    build_mcp_server().run()
