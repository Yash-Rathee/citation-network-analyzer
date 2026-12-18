"""
CLI entry point for `citegraph`:
  citegraph crawl    --seed 1706.03762 --hops 2 --max-papers 2500
  citegraph analyze  --data-dir data
  citegraph eval     --data-dir data
  citegraph app
  citegraph api      --port 8000
  citegraph mcp
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import List, Optional

import networkx as nx
import pandas as pd

import config
from core.analytics import (
    compute_bridge_papers,
    compute_disruption_index,
    compute_intent_weighted_pagerank,
    detect_contrasting_edges,
    detect_hybrid_communities,
)
from core.schemas import CrawlConfig
from data.crawler import SnowballCrawler
from eval.benchmark import format_ablation_markdown, run_evaluation_suite


def cmd_crawl(args: argparse.Namespace) -> int:
    cfg = CrawlConfig(
        seed_arxiv_id=args.seed,
        hops=args.hops,
        max_papers=args.max_papers,
        fetch_specter2=not args.no_specter2,
        use_openalex=not args.no_openalex,
        db_path=args.db,
    )
    crawler = SnowballCrawler(cfg)
    papers_df, edges_df, specter = crawler.crawl()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    papers_df.to_csv(out_dir / "papers.csv", index=False)
    edges_df.to_csv(out_dir / "citation_edges.csv", index=False)
    if specter is not None:
        import numpy as np

        np.save(out_dir / "embeddings.npy", specter)
    print(f"Crawled {len(papers_df)} papers and {len(edges_df)} edges into {out_dir}")
    return 0


def cmd_analyze(args: argparse.Namespace) -> int:
    data_dir = Path(args.data_dir)
    papers_df = pd.read_csv(data_dir / "papers.csv")
    edges_df = pd.read_csv(data_dir / "citation_edges.csv")

    from core.graph import CitationGraph

    cg = CitationGraph(
        papers_csv=str(data_dir / "papers.csv"),
        edges_csv=str(data_dir / "citation_edges.csv"),
        graphml_path=str(data_dir / "citation_network.graphml"),
    )
    contrasting = detect_contrasting_edges(cg.G)
    cd = compute_disruption_index(cg.G)
    pr = compute_intent_weighted_pagerank(cg.G)
    comm_map, modularity, summaries = detect_hybrid_communities(cg.G, papers_df)
    bridges = compute_bridge_papers(cg.G, comm_map, papers_df, top_k=10)

    metrics_df = cg.get_centrality_measures()
    metrics_df["disruption_index"] = metrics_df["paper_id"].map(cd)
    metrics_df["community"] = metrics_df["paper_id"].map(comm_map)
    metrics_df = metrics_df.merge(papers_df[["paper_id", "title", "published", "arxiv_id"]], on="paper_id")
    metrics_df.to_csv(data_dir / "paper_metrics.csv", index=False)

    nx.write_graphml(cg.G, str(data_dir / "citation_network.graphml"))
    summary = {
        "total_papers": len(papers_df),
        "total_edges": len(edges_df),
        "modularity": round(modularity, 4),
        "num_communities": len(summaries),
        "contrasting_edges": len(contrasting),
        "top_bridge_papers": [b["paper_id"] for b in bridges[:5]],
        "top_pagerank": sorted(pr.items(), key=lambda x: x[1], reverse=True)[:5],
    }
    (data_dir / "graph_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    data_dir = Path(args.data_dir)
    papers_df = pd.read_csv(data_dir / "papers.csv")
    from core.graph import CitationGraph

    cg = CitationGraph(
        papers_csv=str(data_dir / "papers.csv"),
        edges_csv=str(data_dir / "citation_edges.csv"),
        graphml_path=str(data_dir / "citation_network.graphml"),
    )
    metrics = run_evaluation_suite(cg.G, papers_df)
    print(metrics.model_dump_json(indent=2))
    print("\n" + format_ablation_markdown(metrics))
    return 0


def cmd_app(_args: argparse.Namespace) -> int:
    app_path = Path(config.PROJECT_ROOT) / "src" / "app.py"
    return subprocess.call([sys.executable, "-m", "streamlit", "run", str(app_path)])


def cmd_api(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run("api.server:app", host=args.host, port=args.port, reload=args.reload)
    return 0


def cmd_mcp(_args: argparse.Namespace) -> int:
    from mcp_server.server import build_mcp_server

    build_mcp_server().run()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="citegraph", description="Citation Network Analyzer CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_crawl = sub.add_parser("crawl", help="Snowball crawl Semantic Scholar + OpenAlex into SQLite")
    p_crawl.add_argument("--seed", default="1706.03762", help="Seed arXiv ID")
    p_crawl.add_argument("--hops", type=int, default=2)
    p_crawl.add_argument("--max-papers", type=int, default=2500)
    p_crawl.add_argument("--db", default="data/crawl_cache.sqlite")
    p_crawl.add_argument("--out-dir", default="data")
    p_crawl.add_argument("--no-specter2", action="store_true")
    p_crawl.add_argument("--no-openalex", action="store_true")
    p_crawl.set_defaults(func=cmd_crawl)

    p_analyze = sub.add_parser("analyze", help="Run intent-weighted graph, CD index, and community analysis")
    p_analyze.add_argument("--data-dir", default="data")
    p_analyze.set_defaults(func=cmd_analyze)

    p_eval = sub.add_parser("eval", help="Run link-prediction, community NMI/ARI, and ablation benchmarks")
    p_eval.add_argument("--data-dir", default="data")
    p_eval.set_defaults(func=cmd_eval)

    p_app = sub.add_parser("app", help="Launch Streamlit UI")
    p_app.set_defaults(func=cmd_app)

    p_api = sub.add_parser("api", help="Launch FastAPI service")
    p_api.add_argument("--host", default="127.0.0.1")
    p_api.add_argument("--port", type=int, default=8000)
    p_api.add_argument("--reload", action="store_true")
    p_api.set_defaults(func=cmd_api)

    p_mcp = sub.add_parser("mcp", help="Run MCP server over stdio")
    p_mcp.set_defaults(func=cmd_mcp)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
