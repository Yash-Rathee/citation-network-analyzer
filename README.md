# Citation Network Analyzer

A multi-agent pipeline and Streamlit app for exploring how research papers relate to each other: semantic search over an arXiv corpus, citation extraction, graph construction, influence metrics, community detection, and LLM-written "genealogy" narratives.

> **Status: working prototype, citation edges are a placeholder.**
> The full pipeline runs end to end, but the citation-edge step does not yet produce real citations. Regex extraction on abstracts links almost nothing inside the corpus, and the notebook falls back to randomly generated edges so the graph can be drawn. Graph metrics (PageRank, betweenness, communities) are therefore **not meaningful yet**. Replacing this step with real citation data is the next milestone (see [Roadmap](#roadmap)).

## What works today

| Component | Description |
|---|---|
| Semantic search | `all-MiniLM-L6-v2` embeddings with a FAISS index over arXiv titles and abstracts |
| Planner agent | Rule-based router (keyword matching) that picks a workflow: search, genealogy, community, metrics or full analysis |
| Searcher agent | Embeds a query and returns the top-k similar papers |
| Citation extractor agent | Regex author-year extraction from abstracts (low recall, see limitations) |
| Graph builder agent | Builds a directed NetworkX graph and computes in-degree, out-degree, PageRank and betweenness centrality |
| Genealogy agent | Traces ancestors and descendants to a chosen depth and, with a Hugging Face token, writes a short narrative with Mistral-7B-Instruct |
| Visualizer agent | Plotly network graph (spring, circular or Kamada-Kawai layout), top-papers chart and citation-flow chart |
| Streamlit app | Five pages: Search Papers, Paper Genealogy, Network Analysis, Research Communities, Metrics Dashboard |

## Architecture

```
query -> PlannerAgent -> SearcherAgent (FAISS) -> CitationExtractorAgent
                                               -> GraphBuilderAgent (NetworkX)
                                               -> GenealogyAgent (optional HF LLM)
                                               -> VisualizerAgent (Plotly)
                                                        |
                                                  Streamlit UI
```

```
src/
  app.py            Streamlit entry point
  config.py         paths, model names, env overrides
  agents/           planner, searcher, citation_extractor, graph_builder,
                    genealogy_analyzer, visualizer
  core/             embeddings, retrieval (FAISS), graph (NetworkX), models, utils
  viz/              Plotly network graph and styles
notebooks/
  01_data_prep.ipynb          fetch arXiv papers, build embeddings and FAISS index
  02_citation_extraction.ipynb extract citations, build edges
  03_graph_analysis.ipynb     centrality, communities, genealogy
  04_visualization.ipynb      static HTML visualizations
```

## Setup

Requires Python 3.10+.

```bash
git clone https://github.com/Yash-Rathee/citation-network-analyzer
cd citation-network-analyzer
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
pip install arxiv jupyter                          # needed by the notebooks
cp env_example .env                                # optional: add HF_API_TOKEN
```

Generate the data (it is not stored in git), then launch the app from the repository root:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/01_data_prep.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/02_citation_extraction.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/03_graph_analysis.ipynb
streamlit run src/app.py
```

`HF_API_TOKEN` is optional and only enables the LLM genealogy narratives. A free Hugging Face token works.

## Configuration

Set in `.env` or the environment: `EMBEDDING_MODEL` (default `all-MiniLM-L6-v2`), `LLM_MODEL` (default `mistralai/Mistral-7B-Instruct-v0.1`), `HF_API_TOKEN`, `DATA_DIR`, `FAISS_INDEX`, `PAPERS_CSV`, `EDGES_CSV`, `GRAPHML_PATH`.

## Known limitations

- **No real citation edges.** arXiv abstracts rarely name cited works, and author-year regex matching found citations in only about 2% of papers. The fallback generates random edges, so all graph metrics are placeholders.
- **Mixed-topic corpus.** The fetched papers span unrelated fields, which gives little genuine structure to detect.
- **Planner is not an LLM.** It routes by keyword, so unusual phrasings fall back to the default strategy.
- **Greedy modularity** on a near-empty graph yields many singleton communities.
- No automated tests yet.

## Roadmap

1. **Real citation data.** Pull reference and citation lists from the Semantic Scholar Graph API (free, no key needed) or OpenAlex instead of regex on abstracts.
2. **Focused corpus.** Seed from one topic (for example RAG or transformers) and expand through citations.
3. **Edge-quality check.** Verify a sample of edges by hand and report precision.
4. **Better communities.** Switch to Louvain or Leiden and report modularity.
5. **Tests and CI**, a deployed demo, and merging this module into PaperCrew.

## Tech stack

Python, Streamlit, NetworkX, Plotly, FAISS, Sentence-Transformers, Hugging Face Inference API, pandas, scikit-learn.

## License

Add a LICENSE file (MIT is a common default).