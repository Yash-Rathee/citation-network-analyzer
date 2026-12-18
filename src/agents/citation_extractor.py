from typing import Dict, List

from core.models import CitationExtractor


class CitationExtractorAgent:
    """
    Citation extractor agent analyzes papers and extracts citations.
    """
    
    def __init__(self):
        """Initialize citation extractor agent."""
        self.extractor = CitationExtractor()
    
    def execute(self, papers: List[Dict]) -> Dict:
        """
        Extract citations from papers.
        
        Args:
            papers: List of paper dictionaries
        
        Returns:
            Dictionary with extracted citations
        """
        enriched_papers = self.extractor.batch_extract(papers)
        
        # Aggregate statistics
        total_citations = sum(len(p.get('citations', [])) for p in enriched_papers)
        unique_authors = set()
        
        for paper in enriched_papers:
            for citation in paper.get('citations', []):
                unique_authors.add(citation['author'])
        
        return {
            'agent': 'citation_extractor',
            'num_papers': len(papers),
            'total_citations': total_citations,
            'unique_cited_authors': len(unique_authors),
            'papers': enriched_papers,
            'status': 'success',
        }
    
    def extract_from_single(self, paper: Dict) -> Dict:
        """
        Extract citations from single paper.
        
        Args:
            paper: Paper dictionary
        
        Returns:
            Paper with citations extracted
        """
        enriched = self.extractor.extract_from_paper(paper)
        
        return {
            'agent': 'citation_extractor',
            'paper_id': paper.get('paper_id'),
            'citations_found': len(enriched.get('citations', [])),
            'paper': enriched,
            'status': 'success',
        }
    
    def get_top_cited_authors(self, papers: List[Dict], top_k: int = 10) -> Dict:
        """
        Get top cited authors from papers.
        
        Args:
            papers: List of paper dictionaries
            top_k: Number of top authors to return
        
        Returns:
            Dictionary with author statistics
        """
        enriched_papers = self.extractor.batch_extract(papers)
        
        # Aggregate author citations
        author_counts = {}
        author_years = {}
        
        for paper in enriched_papers:
            for citation in paper.get('citations', []):
                author = citation['author']
                year = citation['year']
                
                if author not in author_counts:
                    author_counts[author] = 0
                    author_years[author] = []
                
                author_counts[author] += 1
                author_years[author].append(year)
        
        # Sort by citation count
        top_authors = sorted(author_counts.items(), key=lambda x: x[1], reverse=True)[:top_k]
        
        results = []
        for author, count in top_authors:
            years = sorted(author_years[author])
            results.append({
                'author': author,
                'citation_count': count,
                'year_range': f"{min(years)}-{max(years)}",
                'avg_year': sum(years) // len(years),
            })
        
        return {
            'agent': 'citation_extractor',
            'num_papers_analyzed': len(papers),
            'top_authors': results,
            'status': 'success',
        }
    
    def get_citation_patterns(self, papers: List[Dict]) -> Dict:
        """
        Analyze citation patterns (recency, frequency, etc).
        
        Args:
            papers: List of paper dictionaries
        
        Returns:
            Dictionary with citation pattern statistics
        """
        enriched_papers = self.extractor.batch_extract(papers)
        
        years = []
        citation_counts = []
        
        for paper in enriched_papers:
            citations = paper.get('citations', [])
            citation_counts.append(len(citations))
            
            for citation in citations:
                years.append(citation['year'])
        
        if not years:
            return {
                'agent': 'citation_extractor',
                'status': 'no_citations_found',
            }
        
        return {
            'agent': 'citation_extractor',
            'num_papers': len(papers),
            'total_citations': sum(citation_counts),
            'avg_citations_per_paper': sum(citation_counts) / len(papers),
            'earliest_cited_year': min(years),
            'latest_cited_year': max(years),
            'avg_citation_age': 2024 - (sum(years) // len(years)),
            'status': 'success',
        }