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
from core.utils import read_papers_csv
from data.crawler import SnowballCrawler
from eval.benchmark import format_ablation_markdown, run_evaluation_suite


def cmd_crawl(args: argparse.Namespace) -> int:
    cfg = CrawlConfig(
        seed_arxiv_id=args.seed,
        hops=args.hops,
        max_papers=args.max_papers,
        fetch_specter2=not args.no_specter2,
        use_openalex=not args.no_openalex,
        resume=args.resume,
        db_path=args.db,
    )
    crawler = SnowballCrawler(cfg)
    papers_df, edges_df, specter = crawler.crawl()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    papers_df["arxiv_id"] = papers_df["arxiv_id"].astype(str)
    papers_df.to_csv(out_dir / "papers.csv", index=False)
    edges_df.to_csv(out_dir / "citation_edges.csv", index=False)
    if specter is not None:
        import numpy as np

        np.save(out_dir / "embeddings.npy", specter)
    print(f"Crawled {len(papers_df)} papers and {len(edges_df)} edges into {out_dir}")
    return 0


def cmd_analyze(args: argparse.Namespace) -> int:
    data_dir = Path(args.data_dir)
    papers_df = read_papers_csv(data_dir / "papers.csv")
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
    papers_df = read_papers_csv(data_dir / "papers.csv")
    from core.graph import CitationGraph

    cg = CitationGraph(
        papers_csv=str(data_dir / "papers.csv"),
        edges_csv=str(data_dir / "citation_edges.csv"),
        graphml_path=str(data_dir / "citation_network.graphml"),
    )
    metrics = run_evaluation_suite(cg.G, papers_df)
    if not metrics.meaningful and metrics.warning:
        print(f"WARNING: {metrics.warning}", file=sys.stderr)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(metrics.model_dump_json(indent=2), encoding="utf-8")

    print(metrics.model_dump_json(indent=2))
    print("\n" + format_ablation_markdown(metrics))
    return 0


def cmd_app(args: argparse.Namespace) -> int:
    app_path = Path(config.PROJECT_ROOT) / "src" / "app.py"
    cmd = [sys.executable, "-m", "streamlit", "run", str(app_path)]
    if getattr(args, "port", None):
        cmd.extend(["--server.port", str(args.port)])
    if getattr(args, "host", None):
        cmd.extend(["--server.address", str(args.host)])
    return subprocess.call(cmd)


def cmd_eval_embeddings(args: argparse.Namespace) -> int:
    from eval.embedding_benchmark import load_model_registry, run_embedding_benchmark

    data_dir = Path(args.data_dir)
    papers_df = read_papers_csv(data_dir / "papers.csv")
    from core.graph import CitationGraph

    cg = CitationGraph(
        papers_csv=str(data_dir / "papers.csv"),
        edges_csv=str(data_dir / "citation_edges.csv"),
        graphml_path=str(data_dir / "citation_network.graphml"),
    )
    registry = load_model_registry(args.registry)
    if args.models != "all":
        wanted = {m.strip() for m in args.models.split(",")}
        registry = [spec for spec in registry if spec["name"] in wanted or spec["hf_id"] in wanted]
    payload = run_embedding_benchmark(
        papers_df,
        cg.G,
        registry,
        out_dir=args.out_dir,
        batch_size=args.batch_size,
    )
    print(json.dumps(payload["decision"], indent=2))
    return 0
    app_path = Path(config.PROJECT_ROOT) / "src" / "app.py"
    cmd = [sys.executable, "-m", "streamlit", "run", str(app_path)]
    if getattr(args, "port", None):
        cmd.extend(["--server.port", str(args.port)])
    if getattr(args, "host", None):
        cmd.extend(["--server.address", str(args.host)])
    return subprocess.call(cmd)


def cmd_sample_edges(args: argparse.Namespace) -> int:
    from eval.benchmark import sample_edges_for_annotation

    data_dir = Path(args.data_dir)
    out_path = sample_edges_for_annotation(
        papers_csv=str(data_dir / "papers.csv"),
        edges_csv=str(data_dir / "citation_edges.csv"),
        out_csv=args.out,
        n=args.n,
        seed=args.seed,
    )
    print(f"Wrote edge annotation sample to {out_path}")
    return 0


def cmd_score_edges(args: argparse.Namespace) -> int:
    from eval.benchmark import score_annotated_edges

    res = score_annotated_edges(args.csv)
    print(json.dumps(res, indent=2))
    return 0


def cmd_ablation(args: argparse.Namespace) -> int:
    from core.embeddings import EmbeddingGenerator
    from core.graph import CitationGraph
    from eval.benchmark import run_modality_ablation

    data_dir = Path(args.data_dir)
    papers_df = read_papers_csv(data_dir / "papers.csv")
    cg = CitationGraph(
        papers_csv=str(data_dir / "papers.csv"),
        edges_csv=str(data_dir / "citation_edges.csv"),
        graphml_path=str(data_dir / "citation_network.graphml"),
    )
    texts = [
        f"{t}. {s}".strip(". ")
        for t, s in zip(papers_df["title"].fillna(""), papers_df["summary"].fillna(""))
    ]
    gen = EmbeddingGenerator(model_name=config.EMBEDDING_MODEL)
    emb = gen.embed_texts(texts, batch_size=config.EMBEDDING_BATCH_SIZE)
    res = run_modality_ablation(cg.G, papers_df, emb, out_md=args.out)
    print(json.dumps(res, indent=2))
    return 0


def cmd_temporal(args: argparse.Namespace) -> int:
    from core.analytics import (
        compute_field_growth,
        detect_emerging_clusters,
        detect_hybrid_communities,
    )
    from core.graph import CitationGraph

    data_dir = Path(args.data_dir)
    papers_df = read_papers_csv(data_dir / "papers.csv")
    cg = CitationGraph(
        papers_csv=str(data_dir / "papers.csv"),
        edges_csv=str(data_dir / "citation_edges.csv"),
        graphml_path=str(data_dir / "citation_network.graphml"),
    )
    growth = compute_field_growth(papers_df)
    comm_map, _, summaries = detect_hybrid_communities(cg.G, papers_df)
    emerging = detect_emerging_clusters(
        papers_df, comm_map, recent_years=args.recent_years, summaries=summaries
    )
    print(json.dumps({"field_growth": growth, "emerging_clusters": emerging}, indent=2))
    return 0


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
    p_crawl.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True, help="Resume interrupted crawl from SQLite cache")
    p_crawl.set_defaults(func=cmd_crawl)

    p_analyze = sub.add_parser("analyze", help="Run intent-weighted graph, CD index, and community analysis")
    p_analyze.add_argument("--data-dir", default="data")
    p_analyze.set_defaults(func=cmd_analyze)

    p_eval = sub.add_parser("eval", help="Run link-prediction, community NMI/ARI, and ablation benchmarks")
    p_eval.add_argument("--data-dir", default="data")
    p_eval.add_argument("--out", default="results/eval_metrics.json")
    p_eval.set_defaults(func=cmd_eval)

    p_ee = sub.add_parser("eval-embeddings", help="Compare candidate embedding models")
    p_ee.add_argument("--data-dir", default="data")
    p_ee.add_argument("--models", default="all")
    p_ee.add_argument("--registry", default="configs/embedding_models.yaml")
    p_ee.add_argument("--out-dir", default="results/embedding_comparison")
    p_ee.add_argument("--batch-size", type=int, default=config.EMBEDDING_BATCH_SIZE)
    p_ee.set_defaults(func=cmd_eval_embeddings)

    p_se = sub.add_parser("sample-edges", help="Sample N edges into a CSV for manual precision annotation")
    p_se.add_argument("--data-dir", default="data")
    p_se.add_argument("--n", type=int, default=50)
    p_se.add_argument("--seed", type=int, default=42)
    p_se.add_argument("--out", default="results/edge_annotation_sample.csv")
    p_se.set_defaults(func=cmd_sample_edges)

    p_sc = sub.add_parser("score-edges", help="Compute precision and Wilson 95% CI from annotated edges CSV")
    p_sc.add_argument("csv", help="Path to annotated CSV with `correct` column")
    p_sc.set_defaults(func=cmd_score_edges)

    p_ab = sub.add_parser("ablation", help="Run Graph-only vs Text-only vs Hybrid ablation")
    p_ab.add_argument("--data-dir", default="data")
    p_ab.add_argument("--out", default="results/ablation.md")
    p_ab.set_defaults(func=cmd_ablation)

    p_tmp = sub.add_parser("temporal", help="Compute field-growth curve and emerging clusters")
    p_tmp.add_argument("--data-dir", default="data")
    p_tmp.add_argument("--recent-years", type=int, default=2)
    p_tmp.set_defaults(func=cmd_temporal)

    p_app = sub.add_parser("app", help="Launch Streamlit UI")
    p_app.add_argument("--host", default=None, help="Bind address (e.g. 0.0.0.0)")
    p_app.add_argument("--port", type=int, default=None, help="Port (e.g. 8501)")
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
