import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


@pytest.fixture
def sample_corpus(tmp_path):
    """Create a realistic mini citation-network dataset in a temp directory."""
    papers_df = pd.DataFrame([
        {
            "paper_id": 1,
            "arxiv_id": "1706.03762",
            "title": "Attention Is All You Need",
            "authors": "Ashish Vaswani, Noam Shazeer, Niki Parmar",
            "published": "2017-06-12",
            "summary": "We propose the Transformer, a network architecture based solely on self-attention mechanisms without recurrence or convolutions.",
            "categories": "cs.CL",
            "url": "https://arxiv.org/abs/1706.03762",
        },
        {
            "paper_id": 2,
            "arxiv_id": "1810.04805",
            "title": "BERT: Pre-training of Deep Bidirectional Transformers",
            "authors": "Jacob Devlin, Ming-Wei Chang, Kenton Lee",
            "published": "2018-10-11",
            "summary": "Building on Vaswani (2017), we introduce BERT for bidirectional Transformer pre-training on unlabeled text.",
            "categories": "cs.CL",
            "url": "https://arxiv.org/abs/1810.04805",
        },
        {
            "paper_id": 3,
            "arxiv_id": "2005.14165",
            "title": "Language Models are Few-Shot Learners",
            "authors": "Tom Brown, Benjamin Mann, Nick Ryder",
            "published": "2020-05-28",
            "summary": "We scale autoregressive Transformer models introduced by Vaswani (2017) and compare against Devlin (2018) on few-shot tasks.",
            "categories": "cs.CL",
            "url": "https://arxiv.org/abs/2005.14165",
        },
        {
            "paper_id": 4,
            "arxiv_id": "1409.0473",
            "title": "Neural Machine Translation by Jointly Learning to Align and Translate",
            "authors": "Dzmitry Bahdanau, Kyunghyun Cho, Yoshua Bengio",
            "published": "2014-09-01",
            "summary": "We propose an attention alignment mechanism allowing encoder-decoder models to focus on relevant source words.",
            "categories": "cs.CL",
            "url": "https://arxiv.org/abs/1409.0473",
        },
    ])

    edges_df = pd.DataFrame([
        {
            "source": 1,
            "target": 4,
            "citation_sentence": "The Transformer extends soft attention alignment introduced by Bahdanau et al.",
        },
        {
            "source": 2,
            "target": 1,
            "citation_sentence": "Building on Vaswani (2017), BERT uses a multi-layer bidirectional Transformer encoder.",
        },
        {
            "source": 3,
            "target": 1,
            "citation_sentence": "GPT-3 scales the Transformer architecture from Vaswani (2017) to 175B parameters.",
        },
        {
            "source": 3,
            "target": 2,
            "citation_sentence": "We evaluate few-shot generalization in comparison with fine-tuned BERT (Devlin 2018).",
        },
    ])

    citations_df = pd.DataFrame([
        {
            "source_paper_id": 2,
            "source_arxiv_id": "1810.04805",
            "cited_author": "Vaswani",
            "cited_year": 2017,
            "pattern": "author_year_parens",
            "citation_sentence": "Building on Vaswani (2017), we introduce BERT for bidirectional Transformer pre-training on unlabeled text.",
            "cited_paper_id": 1,
        },
        {
            "source_paper_id": 3,
            "source_arxiv_id": "2005.14165",
            "cited_author": "Vaswani",
            "cited_year": 2017,
            "pattern": "author_year_parens",
            "citation_sentence": "We scale autoregressive Transformer models introduced by Vaswani (2017) and compare against Devlin (2018) on few-shot tasks.",
            "cited_paper_id": 1,
        },
    ])

    papers_csv = tmp_path / "papers.csv"
    edges_csv = tmp_path / "citation_edges.csv"
    citations_csv = tmp_path / "all_citations.csv"
    graphml_path = tmp_path / "citation_network.graphml"
    faiss_path = tmp_path / "faiss.index"

    papers_df.to_csv(papers_csv, index=False)
    edges_df.to_csv(edges_csv, index=False)
    citations_df.to_csv(citations_csv, index=False)

    return {
        "tmp_path": tmp_path,
        "papers_csv": str(papers_csv),
        "edges_csv": str(edges_csv),
        "citations_csv": str(citations_csv),
        "graphml_path": str(graphml_path),
        "faiss_path": str(faiss_path),
    }
