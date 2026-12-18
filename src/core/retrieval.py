import numpy as np
import pandas as pd
import faiss
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Tuple
import os


class PaperRetriever:
    """
    Retrieves papers using semantic search with FAISS (cosine similarity) and HuggingFace embeddings.
    """
    
    def __init__(self, papers_csv: str = 'data/papers.csv', 
                 model_name: str = 'all-MiniLM-L6-v2',
                 faiss_index_path: str = 'data/faiss.index',
                 embedding_model=None):
        """
        Initialize paper retriever.
        
        Args:
            papers_csv: Path to papers CSV file
            model_name: HuggingFace model name for embeddings
            faiss_index_path: Path to FAISS index file
            embedding_model: Optional pre-initialized embedding model (useful for testing)
        """
        self.model_name = model_name
        self.faiss_index_path = faiss_index_path
        self.embedding_model = embedding_model or SentenceTransformer(model_name)
        
        # Load papers
        self.papers_df = pd.read_csv(papers_csv)
        self.paper_ids = self.papers_df['paper_id'].values if len(self.papers_df) > 0 else np.array([])
        
        # Load or create FAISS index
        self._load_or_create_index()

    @staticmethod
    def _normalize_vectors(vectors: np.ndarray) -> np.ndarray:
        """Convert vectors to contiguous float32 and L2-normalize in place for cosine similarity."""
        arr = np.ascontiguousarray(vectors, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        faiss.normalize_L2(arr)
        return arr

    def _build_corpus_texts(self) -> List[str]:
        """Build combined title + abstract strings for indexing."""
        titles = self.papers_df['title'].fillna('').astype(str)
        summaries = self.papers_df['summary'].fillna('').astype(str)
        return [f"{t}. {s}".strip('. ') for t, s in zip(titles, summaries)]
    
    def _load_or_create_index(self):
        """Load existing cosine-similarity FAISS index or create a new IndexFlatIP."""
        if os.path.exists(self.faiss_index_path):
            loaded = faiss.read_index(self.faiss_index_path)
            if (
                loaded.metric_type == faiss.METRIC_INNER_PRODUCT
                and loaded.ntotal == len(self.papers_df)
            ):
                self.index = loaded
                return
            print("Existing FAISS index uses legacy metric or mismatched size; rebuilding IndexFlatIP...")

        if len(self.papers_df) == 0:
            raise ValueError("Cannot build FAISS index from an empty papers DataFrame.")

        # Create normalized embeddings for all papers
        print(f"Creating cosine-similarity FAISS index from {len(self.papers_df)} papers...")
        texts = self._build_corpus_texts()
        embeddings = self.embedding_model.encode(texts, show_progress_bar=True)
        embeddings = self._normalize_vectors(embeddings)
        
        # Create inner-product FAISS index (cosine similarity on unit-normalized vectors)
        d = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(d)
        self.index.add(embeddings)
        
        # Save index
        index_dir = os.path.dirname(self.faiss_index_path)
        if index_dir:
            os.makedirs(index_dir, exist_ok=True)
        faiss.write_index(self.index, self.faiss_index_path)
        print(f"Saved index to {self.faiss_index_path}")
    
    def search(self, query: str, k: int = 5) -> List[Dict]:
        """
        Search for papers similar to query using cosine similarity.
        
        Args:
            query: Search query string
            k: Number of top results to return
        
        Returns:
            List of paper dictionaries with cosine similarity scores in [0, 1]
        """
        if k <= 0 or len(self.papers_df) == 0:
            return []

        # Encode and L2-normalize query
        query_embedding = self.embedding_model.encode([query])
        query_embedding = self._normalize_vectors(query_embedding)
        
        # Search FAISS IndexFlatIP (returns inner product == cosine similarity)
        scores, indices = self.index.search(query_embedding, k=min(k, len(self.papers_df)))
        
        # Build results
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.papers_df):
                continue
            paper = self.papers_df.iloc[idx]
            raw_summary = '' if pd.isna(paper['summary']) else str(paper['summary'])
            display_summary = raw_summary[:300] + ('...' if len(raw_summary) > 300 else '')
            cosine_sim = float(np.clip(score, 0.0, 1.0))
            results.append({
                'paper_id': int(paper['paper_id']),
                'arxiv_id': paper['arxiv_id'],
                'title': paper['title'],
                'authors': paper['authors'],
                'published': paper['published'],
                'summary': display_summary,
                'categories': paper['categories'],
                'url': paper['url'],
                'similarity_score': cosine_sim,
            })
        
        return results
    
    def get_paper_by_id(self, paper_id: int) -> Dict:
        """Get paper details by paper ID."""
        paper = self.papers_df[self.papers_df['paper_id'] == paper_id]
        if len(paper) == 0:
            return None
        
        paper = paper.iloc[0]
        return {
            'paper_id': int(paper['paper_id']),
            'arxiv_id': paper['arxiv_id'],
            'title': paper['title'],
            'authors': paper['authors'],
            'published': paper['published'],
            'summary': paper['summary'],
            'categories': paper['categories'],
            'url': paper['url'],
        }
    
    def batch_search(self, queries: List[str], k: int = 5) -> Dict[str, List[Dict]]:
        """
        Search multiple queries at once.
        
        Args:
            queries: List of query strings
            k: Number of top results per query
        
        Returns:
            Dictionary with query -> results mapping
        """
        results = {}
        for query in queries:
            results[query] = self.search(query, k=k)
        return results
    
    def get_all_papers(self) -> pd.DataFrame:
        """Get all papers dataframe."""
        return self.papers_df.copy()