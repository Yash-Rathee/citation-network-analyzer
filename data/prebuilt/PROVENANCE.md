# Prebuilt Demo Corpus Provenance

This directory (`data/prebuilt/`) contains a **hand-curated 16-paper, 24-edge demo sample** covering foundational Transformer and Retrieval-Augmented Generation (RAG) papers (2014–2024).

## Important Provenance Notes

- **`citation_edges.csv` (`source_api = curated`):** The citation relationships, `citation_sentence` texts, `intents`, and `is_influential` flags in this demo sample are **hand-annotated paraphrases**, not raw output from the Semantic Scholar or OpenAlex APIs.
- **Purpose:** This sample exists solely so `citegraph app` / `streamlit run src/app.py` and unit tests can run out of the box without requiring a live network crawl. It is **not** a statistically meaningful evaluation benchmark.

## arXiv ID Verification Log (verified against `export.arxiv.org/api/query`)

All 16 rows in `papers.csv` were checked by `title` against `https://export.arxiv.org/api/query` on 2026-12-18:

The earlier log was produced by float parsing. It reported a spurious trailing zero for row 1 and
omitted a real trailing zero for row 16. The CSV already contained `2404.16130` for row 16.

| `paper_id` | Title | Previous `arxiv_id` | Verified `arxiv_id` | Status |
|---:|---|---|---|---|
| 1 | Neural Machine Translation by Jointly Learning to Align and Translate | `1409.04730` | `1409.0473` | **Fixed** (float parsing) |
| 2 | Attention Is All You Need | `1706.03762` | `1706.03762` | Verified |
| 3 | BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding | `1810.04805` | `1810.04805` | Verified |
| 4 | RoBERTa: A Robustly Optimized BERT Pretraining Approach | `1907.11692` | `1907.11692` | Verified |
| 5 | Dense Passage Retrieval for Open-Domain Question Answering | `1908.08962` | `2004.04906` | **Fixed** (was *Well-Read Students Learn Better*) |
| 6 | Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks | `2005.11401` | `2005.11401` | Verified |
| 7 | Language Models are Few-Shot Learners | `2005.14165` | `2005.14165` | Verified |
| 8 | REALM: Retrieval-Augmented Language Model Pre-Training | `2004.04906` | `2002.08909` | **Fixed** (was *Dense Passage Retrieval*) |
| 9 | Improving language models by retrieving from trillions of tokens | `2112.04426` | `2112.04426` | Verified |
| 10 | Chain-of-Thought Prompting Elicits Reasoning in Large Language Models | `2201.11903` | `2201.11903` | Verified |
| 11 | ReAct: Synergizing Reasoning and Acting in Language Models | `2210.03629` | `2210.03629` | Verified |
| 12 | LLaMA: Open and Efficient Foundation Language Models | `2302.13971` | `2302.13971` | Verified |
| 13 | Active Retrieval Augmented Generation | `2305.14283` | `2305.06983` | **Fixed** (was *Query Rewriting for RAG*) |
| 14 | Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection | `2310.11511` | `2310.11511` | Verified |
| 15 | Corrective Retrieval Augmented Generation | `2401.15884` | `2401.15884` | Verified |
| 16 | From Local to Global: A Graph RAG Approach to Query-Focused Summarization | `2404.16130` | `2404.16130` | Verified |

Dependent files (`paper_metrics.csv`, `citation_network.graphml`, `graph_summary.json`) were regenerated via `citegraph analyze --data-dir data/prebuilt`.
