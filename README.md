# citegraph (Citation Network Analyzer)

**Map a research field: schools of thought, bridge papers, disruption scores, and reading order.**

`citegraph` is a multi-agent citation-network analysis platform that crawls real citation graphs from Semantic Scholar and OpenAlex into a local SQLite cache, computes intent-weighted PageRank, Disruption Index (CD), hybrid communities, contrasting-edge detection (optional cross-encoder NLI with lexical cue heuristic fallback), and link-prediction benchmarks, and exposes the workflow through a **Streamlit UI**, a **FastAPI service**, a **CLI**, and an **MCP server**.

## Architecture

```mermaid
flowchart TD
    S2["Semantic Scholar Graph API<br/>(isInfluential, intents, contexts, SPECTER2)"] --> C["SQLite Cache & Snowball Crawler<br/>(src/data/crawler.py)"]
    OA["OpenAlex Works API<br/>(referenced_works)"] --> C
    C --> D["papers.csv / citation_edges.csv"]
    D --> A["Core Analytics (src/core/analytics.py)<br/>Weighted PageRank | CD Index | Hybrid Communities<br/>Contrasting Edges (NLI / Lexical) | Link Prediction | Reading Path"]
    A --> LG["LangGraph StateGraph<br/>(Planner -> Searcher -> Extractor -> Graph -> Genealogy + AURA Verifier -> Visualizer)"]
    LG --> UI["Streamlit UI (src/app.py)"]
    A --> API["FastAPI Service (src/api/server.py)"]
    A --> MCP["MCP Server (src/mcp_server/server.py)"]
```

## Quick Start (Curated Demo Sample)

The repository ships a **hand-curated 16-paper, 24-edge demo sample** in [`data/prebuilt/`](data/prebuilt/PROVENANCE.md) so the UI and API start immediately without running notebooks or a live crawl first. See [`data/prebuilt/PROVENANCE.md`](data/prebuilt/PROVENANCE.md) for exact provenance and arXiv ID verification details.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

# Launch Streamlit UI
citegraph app                    # or: streamlit run src/app.py

# Launch FastAPI service
citegraph api --port 8000

# Run MCP server over stdio
citegraph mcp
```

## Crawling & Analyzing a Full Field (2k–5k Papers)

```bash
# 1. Snowball crawl from a seed paper into SQLite
citegraph crawl --seed 1706.03762 --hops 2 --max-papers 2500

# 2. Compute intent-weighted PageRank, CD index, contrasting edges, & hybrid communities
citegraph analyze --data-dir data

# 3. Run link-prediction & community alignment benchmarks
citegraph eval --data-dir data
```

Optional `.env` settings (see [`env_example`](env_example)): `HF_API_TOKEN`, `S2_API_KEY`, `EMBEDDING_MODEL` (default `all-MiniLM-L6-v2`), `NLI_MODEL`, `LLM_MODEL`.

## Evaluation Status

Full-corpus evaluation on a 2k–5k paper crawl is **not yet run**. On small corpora (< 200 papers or < 100 edges, including the 16-paper curated demo sample), `citegraph eval` marks results `"meaningful": false` because metrics on tiny graphs are not statistically meaningful.

| Benchmark | Status | Output File |
|---|---|---|
| Full-crawl Link Prediction & Community NMI/ARI | not yet run | `results/eval_metrics.json` |
| Embedding Model Comparison | not yet run (on full crawl) | `results/embedding_comparison/results.md` |
| Modality Ablation (Graph vs Text vs Hybrid) | not yet run (on full crawl) | `results/ablation.md` |
| Hand-checked 50-edge Precision | not yet run | `citegraph sample-edges` / `score-edges` |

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

- **Prebuilt sample is a demo only:** `data/prebuilt/` contains 16 papers / 24 hand-curated edges (see [`data/prebuilt/PROVENANCE.md`](data/prebuilt/PROVENANCE.md)). Full-field evaluation requires running `citegraph crawl` (2k–5k papers).
- **Contrasting-edge detector default:** Unless `NLI_MODEL` is enabled and available locally, contrasting-edge detection falls back to a deterministic lexical cue heuristic; every edge records `"detector": "nli" | "lexical"`.
- **Leiden optional dependency:** `detect_hybrid_communities` uses `leidenalg` + `igraph` when `[full]` is installed and falls back to NetworkX Louvain otherwise.
- **API rate limits:** Unauthenticated Semantic Scholar / OpenAlex requests are rate-limited; `S2_API_KEY` is recommended for large crawls.
- **Manual benchmarks:** 50-edge precision and labeled retrieval Recall@k require domain-expert annotation.

## License

MIT — see [`LICENSE`](LICENSE).
