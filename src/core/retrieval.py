import numpy as np
import pandas as pd
import faiss
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Tuple
import os


class PaperRetriever:
    """
    Retrieves papers using semantic search with FAISS and HuggingFace embeddings.
    """
    
    def __init__(self, papers_csv: str = 'data/papers.csv', 
                 model_name: str = 'all-MiniLM-L6-v2',
                 faiss_index_path: str = 'data/faiss.index'):
        """
        Initialize paper retriever.
        
        Args:
            papers_csv: Path to papers CSV file
            model_name: HuggingFace model name for embeddings
            faiss_index_path: Path to FAISS index file
        """
        self.model_name = model_name
        self.faiss_index_path = faiss_index_path
        self.embedding_model = SentenceTransformer(model_name)
        
        # Load papers
        self.papers_df = pd.read_csv(papers_csv)
        self.paper_ids = self.papers_df['paper_id'].values
        
        # Load or create FAISS index
        self._load_or_create_index()
    
    def _load_or_create_index(self):
        """Load existing FAISS index or create new one."""
        if os.path.exists(self.faiss_index_path):
            self.index = faiss.read_index(self.faiss_index_path)
        else:
            # Create embeddings for all papers
            print(f"Creating FAISS index from {len(self.papers_df)} papers...")
            summaries = self.papers_df['summary'].values
            embeddings = self.embedding_model.encode(summaries, show_progress_bar=True)
            
            # Create FAISS index
            d = embeddings.shape[1]
            self.index = faiss.IndexFlatL2(d)
            self.index.add(embeddings.astype(np.float32))
            
            # Save index
            faiss.write_index(self.index, self.faiss_index_path)
            print(f"Saved index to {self.faiss_index_path}")
    
    def search(self, query: str, k: int = 5) -> List[Dict]:
        """
        Search for papers similar to query.
        
        Args:
            query: Search query string
            k: Number of top results to return
        
        Returns:
            List of paper dictionaries with similarity scores
        """
        # Encode query
        query_embedding = self.embedding_model.encode([query])[0]
        query_embedding = np.array([query_embedding]).astype(np.float32)
        
        # Search FAISS index
        distances, indices = self.index.search(query_embedding, k=min(k, len(self.papers_df)))
        
        # Build results
        results = []
        for i, idx in enumerate(indices[0]):
            paper = self.papers_df.iloc[idx]
            results.append({
                'paper_id': int(paper['paper_id']),
                'arxiv_id': paper['arxiv_id'],
                'title': paper['title'],
                'authors': paper['authors'],
                'published': paper['published'],
                'summary': paper['summary'][:300] + '...',
                'categories': paper['categories'],
                'url': paper['url'],
                'similarity_score': 1 / (1 + distances[0][i])  # Convert distance to similarity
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