from typing import Dict, List

from core.retrieval import PaperRetriever


class SearcherAgent:
    """
    Searcher agent retrieves papers using semantic search.
    """
    
    def __init__(self, papers_csv: str = 'data/papers.csv',
                 model_name: str = 'all-MiniLM-L6-v2',
                 faiss_index_path: str = 'data/faiss.index'):
        """
        Initialize searcher agent.
        
        Args:
            papers_csv: Path to papers CSV
            model_name: HuggingFace model for embeddings
            faiss_index_path: Path to FAISS index
        """
        self.retriever = PaperRetriever(
            papers_csv=papers_csv,
            model_name=model_name,
            faiss_index_path=faiss_index_path
        )
    
    def execute(self, query: str, k: int = 10) -> Dict:
        """
        Execute search for papers.
        
        Args:
            query: Search query
            k: Number of results
        
        Returns:
            Dictionary with search results and metadata
        """
        results = self.retriever.search(query, k=k)
        
        return {
            'agent': 'searcher',
            'query': query,
            'num_results': len(results),
            'papers': results,
            'status': 'success' if len(results) > 0 else 'no_results',
        }
    
    def search_multiple(self, queries: List[str], k: int = 5) -> Dict:
        """
        Execute search for multiple queries.
        
        Args:
            queries: List of search queries
            k: Number of results per query
        
        Returns:
            Dictionary with results for each query
        """
        all_results = {}
        
        for query in queries:
            results = self.retriever.search(query, k=k)
            all_results[query] = results
        
        return {
            'agent': 'searcher',
            'queries': queries,
            'results': all_results,
            'status': 'success',
        }
    
    def search_by_keywords(self, keywords: List[str], k: int = 5) -> Dict:
        """
        Search by multiple keywords (combines them).
        
        Args:
            keywords: List of keywords
            k: Number of results
        
        Returns:
            Combined search results
        """
        combined_query = ' '.join(keywords)
        return self.execute(combined_query, k=k)
    
    def get_similar_papers(self, paper_id: int, k: int = 5) -> Dict:
        """
        Get papers similar to a given paper.
        
        Args:
            paper_id: Paper ID
            k: Number of similar papers
        
        Returns:
            Dictionary with similar papers
        """
        paper = self.retriever.get_paper_by_id(paper_id)
        
        if not paper:
            return {
                'agent': 'searcher',
                'paper_id': paper_id,
                'status': 'not_found',
            }
        
        # Use title and summary for similarity search
        query = f"{paper['title']} {paper['summary'][:300]}"
        results = self.retriever.search(query, k=k+1)  # +1 to exclude self
        
        # Filter out the paper itself
        results = [r for r in results if r['paper_id'] != paper_id][:k]
        
        return {
            'agent': 'searcher',
            'paper_id': paper_id,
            'reference_paper': paper,
            'similar_papers': results,
            'num_results': len(results),
            'status': 'success',
        }
    
    def get_papers_by_category(self, category: str, k: int = 10) -> Dict:
        """
        Get papers by category.
        
        Args:
            category: Paper category (e.g., 'cs.LG')
            k: Number of results
        
        Returns:
            Dictionary with papers in category
        """
        all_papers = self.retriever.get_all_papers()
        category_papers = all_papers[all_papers['categories'] == category]
        
        # Return top k by date
        top_papers = category_papers.nlargest(k, 'published')
        
        results = []
        for idx, row in top_papers.iterrows():
            results.append({
                'paper_id': int(row['paper_id']),
                'arxiv_id': row['arxiv_id'],
                'title': row['title'],
                'authors': row['authors'],
                'published': row['published'],
                'summary': row['summary'][:300] + '...',
                'categories': row['categories'],
                'url': row['url'],
            })
        
        return {
            'agent': 'searcher',
            'category': category,
            'num_results': len(results),
            'papers': results,
            'status': 'success',
        }