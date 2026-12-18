# citegraph (Citation Network Analyzer)

**Map a research field: schools of thought, bridge papers, disruption scores, and reading order.**

`citegraph` is a multi-agent citation-network analysis platform that crawls real citation graphs from Semantic Scholar and OpenAlex into a local SQLite cache, runs intent-weighted PageRank, Disruption Index (CD), hybrid community detection, NLI disagreement detection, and link-prediction benchmarks, and exposes the workflow through a **Streamlit UI**, a **FastAPI service**, a **CLI**, and an **MCP server**.

## Architecture

```text
  Semantic Scholar Graph API (isInfluential, intents, contexts, SPECTER2)
+ OpenAlex Works API (referenced_works)
        │
        ▼ (2-hop snowball crawl + backoff)
  SQLite Cache (data/crawl_cache.sqlite) ──► papers.csv / citation_edges.csv
        │
        ▼
  Core Analytics (src/core/analytics.py)
   ├─ Intent-weighted PageRank + NLI contrasting edges ("map of disagreement")
   ├─ Disruption Index (CD) + Cross-community bridge papers
   ├─ Hybrid communities (Leiden/Louvain on citations + embeddings) + TF-IDF labels
   ├─ Link prediction evaluation (Adamic-Adar vs Embedding Cosine vs Hybrid)
   └─ Topological + PageRank + Betweenness 8-paper reading-path generator
        │
        ├──► LangGraph StateGraph (PlannerAgent -> Searcher -> Extractor -> Graph -> Genealogy + AURA Verifier -> Visualizer)
        ├──► Streamlit UI (src/app.py) — Cytoscape.js click-to-inspect, filters, heatmap, GraphML export
        ├──► FastAPI Service (src/api/server.py) — /search, /lineage/{id}, /reading-path, /metrics, /communities
        └──► MCP Server (src/mcp_server/server.py) — trace_lineage, reading_path, search_papers, disruption_metrics
```

## Quick Start (Instant Prebuilt Demo)

The repository ships a curated prebuilt dataset in `data/prebuilt/` (16 landmark Transformer & RAG papers, 24 real citation edges) so the app and API work immediately without running notebooks first:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

# Launch Streamlit UI immediately
citegraph app                    # or: streamlit run src/app.py

# Or launch the FastAPI service
citegraph api --port 8000

# Or run the MCP server over stdio
citegraph mcp
```

## Crawling & Analyzing a Full Field (2k–5k Papers)

```bash
# 1. Snowball crawl from a seed paper (e.g. Attention Is All You Need) into SQLite
citegraph crawl --seed 1706.03762 --hops 2 --max-papers 2500

# 2. Compute intent-weighted PageRank, CD index, contrasting edges, & hybrid communities
citegraph analyze --data-dir data

# 3. Run link-prediction & community alignment benchmarks
citegraph eval --data-dir data
```

Optional `.env` settings (see [env_example](file:///d:/citation-network-analyzer/env_example)): `HF_API_TOKEN`, `S2_API_KEY`, `EMBEDDING_MODEL` (default `all-MiniLM-L6-v2`), `LLM_MODEL`.

## Evaluation Results (Prebuilt Corpus Baseline)

Measured via `citegraph eval --data-dir data/prebuilt` (16 papers, 24 real citation edges, 20% held-out edges = 5 test edges):

| Metric | Observed Value | Notes |
|---|---:|---|
| Hybrid Community Modularity | `0.4014` | Louvain over citation + similarity graph |
| Adamic-Adar (Graph-only) ROC-AUC | `0.5740` | Hits@10: `0.2000`, Hits@20: `0.4000` |

> **Note:** Full-corpus metrics (2k–5k papers) for Community NMI/ARI vs. arXiv categories, Retrieval Recall@k on a labeled query set, hand-checked 50-edge precision, and the full 3-row modality ablation (Graph-only vs. Text-only vs. Hybrid) are populated after running `citegraph crawl` + `citegraph eval` on a full crawl with embeddings.

## Case Study: Prebuilt Transformer-to-RAG Lineage (2014–2024)

Running `citegraph analyze` and the **Reading Path & Disruption** view on `data/prebuilt/` surfaces:
- **Foundational Anchors & Bridge Papers:** *Attention Is All You Need* (`1706.03762`), *BERT* (`1810.04805`), and *RAG* (`2005.11401`) connect pretraining architectures to retrieval-augmented generation (*FLARE*, *Self-RAG*, *CRAG*, *GraphRAG*).
- **Map of Disagreement (Contrasting Edges):** NLI/contrastive stance detection flags explicit critique/contrast citations (e.g., *RoBERTa* finding *BERT* was undertrained; *Self-RAG*, *CRAG*, *FLARE*, and *GraphRAG* contrasting against standard single-pass vector RAG).
- **Ordered Reading Path:** Topological dependency ordering places *Bahdanau et al. (2014)* → *Vaswani et al. (2017)* → *BERT (2018)* → *DPR (2020)* → *RAG (2020)* → *Self-RAG / CRAG / GraphRAG (2023–2024)*.

## Engineering & Testing

```bash
ruff check src tests
nbstripout --verify notebooks/*.ipynb
pytest -v
```

Docker:

```bash
docker build -t citegraph .
docker run -p 8501:8501 citegraph
```

## Limitations

- **Prebuilt sample size:** `data/prebuilt/` contains 16 papers / 24 edges for instant startup and CI; full field structure requires running `citegraph crawl` (2k–5k papers).
- **NLI stance fallback:** Without a downloaded HuggingFace NLI cross-encoder model, contrasting-edge detection uses a deterministic lexical cue heuristic.
- **Leiden optional dependency:** `detect_hybrid_communities` uses `leidenalg` + `igraph` when installed and falls back to NetworkX Louvain otherwise.
- **API rate limits:** Unauthenticated Semantic Scholar / OpenAlex requests are rate-limited; `S2_API_KEY` is recommended for large crawls.
- **Hand-labeled benchmarks:** 50-edge precision and labeled retrieval Recall@k require domain-expert manual annotation.

## License

MIT — see [LICENSE](file:///d:/citation-network-analyzer/LICENSE).
