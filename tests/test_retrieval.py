import faiss
import numpy as np

from core.retrieval import PaperRetriever


class DummyEmbeddingModel:
    """Deterministic bag-of-keywords embedding model with unnormalized outputs."""

    KEYWORDS = ["transformer", "attention", "bert", "bidirectional", "few-shot", "translation"]

    def encode(self, texts, show_progress_bar=False):
        vecs = []
        for text in texts:
            lower = str(text).lower()
            # Intentionally unnormalized magnitudes (scaled by 5) to verify FAISS L2 normalization
            v = np.array([5.0 if kw in lower else 0.1 for kw in self.KEYWORDS], dtype=np.float32)
            vecs.append(v)
        return np.vstack(vecs)


def test_faiss_uses_normalized_inner_product(sample_corpus):
    retriever = PaperRetriever(
        papers_csv=sample_corpus["papers_csv"],
        faiss_index_path=sample_corpus["faiss_path"],
        embedding_model=DummyEmbeddingModel(),
    )

    assert isinstance(retriever.index, faiss.IndexFlatIP)
    assert retriever.index.metric_type == faiss.METRIC_INNER_PRODUCT

    # Verify stored vectors are unit-normalized
    stored = retriever.index.reconstruct_n(0, retriever.index.ntotal)
    norms = np.linalg.norm(stored, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)

    results = retriever.search("bidirectional bert transformer", k=3)
    assert len(results) == 3
    assert results[0]["paper_id"] == 2
    assert 0.9 <= results[0]["similarity_score"] <= 1.0
    assert results[0]["similarity_score"] >= results[1]["similarity_score"]


def test_rebuilds_legacy_l2_index(sample_corpus):
    # Write a legacy IndexFlatL2 index to disk first
    legacy = faiss.IndexFlatL2(len(DummyEmbeddingModel.KEYWORDS))
    legacy.add(np.ones((4, len(DummyEmbeddingModel.KEYWORDS)), dtype=np.float32))
    faiss.write_index(legacy, sample_corpus["faiss_path"])

    retriever = PaperRetriever(
        papers_csv=sample_corpus["papers_csv"],
        faiss_index_path=sample_corpus["faiss_path"],
        embedding_model=DummyEmbeddingModel(),
    )

    assert isinstance(retriever.index, faiss.IndexFlatIP)
    assert retriever.index.metric_type == faiss.METRIC_INNER_PRODUCT
