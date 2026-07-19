from typing import Dict, List
import pandas as pd
from core.graph import CitationGraph


class GraphBuilderAgent:
    """
    Graph builder agent constructs and analyzes citation networks.
    """
    
    def __init__(self, papers_csv: str = 'data/papers.csv',
                 edges_csv: str = 'data/citation_edges.csv',
                 graphml_path: str = 'data/citation_network.graphml'):
        """
        Initialize graph builder agent.
        
        Args:
            papers_csv: Path to papers CSV
            edges_csv: Path to edges CSV
            graphml_path: Path to GraphML file
        """
        self.graph = CitationGraph(
            papers_csv=papers_csv,
            edges_csv=edges_csv,
            graphml_path=graphml_path
        )
    
    def execute(self) -> Dict:
        """
        Execute full graph analysis.
        
        Returns:
            Dictionary with graph statistics and metrics
        """
        stats = self.graph.get_graph_stats()
        top_papers = self.graph.get_top_papers('pagerank', top_k=10)
        
        return {
            'agent': 'graph_builder',
            'graph_stats': stats,
            'top_papers': top_papers,
            'status': 'success',
        }
    
    def get_top_papers(self, metric: str = 'pagerank', top_k: int = 10) -> Dict:
        """
        Get top papers by metric.
        
        Args:
            metric: 'pagerank', 'in_degree', 'betweenness'
            top_k: Number of top papers
        
        Returns:
            Dictionary with top papers
        """
        try:
            papers = self.graph.get_top_papers(metric, top_k)
            return {
                'agent': 'graph_builder',
                'metric': metric,
                'top_papers': papers,
                'num_results': len(papers),
                'status': 'success',
            }
        except Exception as e:
            return {
                'agent': 'graph_builder',
                'metric': metric,
                'error': str(e),
                'status': 'error',
            }
    
    def get_paper_neighbors(self, paper_id: int) -> Dict:
        """
        Get papers that cite and are cited by paper.
        
        Args:
            paper_id: Paper ID
        
        Returns:
            Dictionary with neighbor information
        """
        neighbors = self.graph.get_paper_neighbors(paper_id)
        
        if not neighbors:
            return {
                'agent': 'graph_builder',
                'paper_id': paper_id,
                'status': 'not_found',
            }
        
        return {
            'agent': 'graph_builder',
            'paper_id': paper_id,
            'cites': neighbors['cites'],
            'cited_by': neighbors['cited_by'],
            'num_cites': len(neighbors['cites']),
            'num_cited_by': len(neighbors['cited_by']),
            'status': 'success',
        }
    
    def get_communities(self) -> Dict:
        """
        Detect research communities in network.
        
        Returns:
            Dictionary with community information
        """
        communities = self.graph.get_communities()
        
        # Analyze communities
        community_stats = {}
        for paper_id, comm_id in communities.items():
            if comm_id not in community_stats:
                community_stats[comm_id] = {'papers': [], 'avg_influence': 0}
            community_stats[comm_id]['papers'].append(paper_id)
        
        return {
            'agent': 'graph_builder',
            'num_communities': len(community_stats),
            'community_sizes': [len(v['papers']) for v in community_stats.values()],
            'communities': communities,
            'status': 'success',
        }
    
    def get_shortest_path(self, source_id: int, target_id: int) -> Dict:
        """
        Get shortest citation path between two papers.
        
        Args:
            source_id: Source paper ID
            target_id: Target paper ID
        
        Returns:
            Dictionary with path information
        """
        path = self.graph.get_shortest_path(source_id, target_id)
        
        if not path:
            return {
                'agent': 'graph_builder',
                'source_id': source_id,
                'target_id': target_id,
                'status': 'no_path',
            }
        
        return {
            'agent': 'graph_builder',
            'source_id': source_id,
            'target_id': target_id,
            'path': path,
            'path_length': len(path),
            'status': 'success',
        }
    
    def get_influence_metrics(self, paper_id: int) -> Dict:
        """
        Get detailed influence metrics for paper.
        
        Args:
            paper_id: Paper ID
        
        Returns:
            Dictionary with influence metrics
        """
        # Get centrality measures
        centrality_df = self.graph.get_centrality_measures()
        paper_metrics = centrality_df[centrality_df['paper_id'] == paper_id]
        
        if len(paper_metrics) == 0:
            return {
                'agent': 'graph_builder',
                'paper_id': paper_id,
                'status': 'not_found',
            }
        
        metrics = paper_metrics.iloc[0].to_dict()
        
        return {
            'agent': 'graph_builder',
            'paper_id': paper_id,
            'metrics': metrics,
            'status': 'success',
        }
    
    def get_graph_stats(self) -> Dict:
        """Get basic graph statistics."""
        stats = self.graph.get_graph_stats()
        
        return {
            'agent': 'graph_builder',
            'stats': stats,
            'status': 'success',
        }
    
    def get_connected_component(self, paper_id: int) -> Dict:
        """
        Get weakly connected component containing paper.
        
        Args:
            paper_id: Paper ID
        
        Returns:
            Dictionary with component papers
        """
        component = self.graph.get_connected_component(paper_id)
        
        return {
            'agent': 'graph_builder',
            'paper_id': paper_id,
            'component_size': len(component),
            'component_papers': component,
            'status': 'success',
        }