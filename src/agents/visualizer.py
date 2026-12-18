from typing import Dict, List

import pandas as pd
import plotly.graph_objects as go

from core.graph import CitationGraph
from core.utils import read_papers_csv
from viz.network_graph import NetworkGraphVisualizer


class VisualizerAgent:
    """
    Visualizer agent creates interactive visualizations.
    """
    
    def __init__(self, papers_csv: str = 'data/papers.csv',
                 edges_csv: str = 'data/citation_edges.csv',
                 graphml_path: str = 'data/citation_network.graphml',
                 metrics_csv: str = 'data/paper_metrics.csv'):
        """
        Initialize visualizer agent.
        
        Args:
            papers_csv: Path to papers CSV
            edges_csv: Path to edges CSV
            graphml_path: Path to GraphML file
            metrics_csv: Path to metrics CSV
        """
        self.graph = CitationGraph(
            papers_csv=papers_csv,
            edges_csv=edges_csv,
            graphml_path=graphml_path
        )
        
        self.papers_df = read_papers_csv(papers_csv)
        
        # Load metrics if available
        try:
            self.metrics_df = pd.read_csv(metrics_csv)
        except Exception:
            self.metrics_df = None
        
        self.visualizer = NetworkGraphVisualizer(
            self.graph.G,
            self.papers_df,
            self.metrics_df
        )
    
    def execute(self, viz_type: str = 'network') -> Dict:
        """
        Execute visualization creation.
        
        Args:
            viz_type: Type of visualization ('network', 'top_papers', 'communities')
        
        Returns:
            Dictionary with visualization figure
        """
        try:
            if viz_type == 'network':
                fig = self.visualizer.create_network_graph()
            elif viz_type == 'top_papers':
                fig = self.visualizer.create_top_papers_chart()
            elif viz_type == 'communities':
                communities = self.graph.get_communities()
                fig = self.visualizer.create_community_graph(communities)
            else:
                fig = self.visualizer.create_network_graph()
            
            return {
                'agent': 'visualizer',
                'viz_type': viz_type,
                'figure': fig,
                'status': 'success',
            }
        except Exception as e:
            return {
                'agent': 'visualizer',
                'viz_type': viz_type,
                'error': str(e),
                'status': 'error',
            }
    
    def create_network_graph(self, layout: str = 'spring', 
                            node_color_metric: str = 'pagerank',
                            node_size_metric: str = 'in_degree') -> Dict:
        """
        Create network graph visualization.
        
        Args:
            layout: Layout algorithm ('spring', 'circular', 'kamada_kawai')
            node_color_metric: Metric for node color
            node_size_metric: Metric for node size
        
        Returns:
            Dictionary with figure
        """
        try:
            fig = self.visualizer.create_network_graph(
                layout=layout,
                node_color_metric=node_color_metric,
                node_size_metric=node_size_metric
            )
            
            return {
                'agent': 'visualizer',
                'viz_type': 'network',
                'layout': layout,
                'figure': fig,
                'status': 'success',
            }
        except Exception as e:
            return {
                'agent': 'visualizer',
                'error': str(e),
                'status': 'error',
            }
    
    def create_top_papers_chart(self, metric: str = 'pagerank', 
                               top_k: int = 15) -> Dict:
        """
        Create bar chart of top papers.
        
        Args:
            metric: Metric to rank by
            top_k: Number of top papers
        
        Returns:
            Dictionary with figure
        """
        try:
            fig = self.visualizer.create_top_papers_chart(metric=metric, top_k=top_k)
            
            return {
                'agent': 'visualizer',
                'viz_type': 'top_papers',
                'metric': metric,
                'figure': fig,
                'status': 'success',
            }
        except Exception as e:
            return {
                'agent': 'visualizer',
                'error': str(e),
                'status': 'error',
            }
    
    def create_community_graph(self) -> Dict:
        """Create network graph colored by community."""
        try:
            communities = self.graph.get_communities()
            fig = self.visualizer.create_community_graph(communities)
            
            return {
                'agent': 'visualizer',
                'viz_type': 'communities',
                'figure': fig,
                'status': 'success',
            }
        except Exception as e:
            return {
                'agent': 'visualizer',
                'error': str(e),
                'status': 'error',
            }
    
    def create_citation_flow_chart(self) -> Dict:
        """Create citation year gap histogram."""
        try:
            import config
            citation_flows = pd.read_csv(config.CITATION_FLOWS_CSV)
            fig = self.visualizer.create_citation_flow_chart(citation_flows)
            
            return {
                'agent': 'visualizer',
                'viz_type': 'citation_flow',
                'figure': fig,
                'status': 'success',
            }
        except Exception as e:
            return {
                'agent': 'visualizer',
                'error': str(e),
                'status': 'error',
            }
    
    def create_comparison_chart(self, paper_ids: List[int]) -> Dict:
        """
        Create comparison chart for multiple papers.
        
        Args:
            paper_ids: List of paper IDs to compare
        
        Returns:
            Dictionary with figure
        """
        try:
            if self.metrics_df is None:
                return {
                    'agent': 'visualizer',
                    'status': 'error',
                    'error': 'Metrics data not available',
                }
            
            comparison_data = self.metrics_df[self.metrics_df['paper_id'].isin(paper_ids)]
            
            fig = go.Figure()
            
            # Add traces for each metric
            for idx, row in comparison_data.iterrows():
                fig.add_trace(go.Scatterpolar(
                    r=[row['in_degree'], row['pagerank'], row['betweenness_centrality']],
                    theta=['In-Degree', 'PageRank', 'Betweenness'],
                    fill='toself',
                    name=row['title'][:30]
                ))
            
            fig.update_layout(
                polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
                showlegend=True,
                height=600,
                title='<b>Paper Metrics Comparison</b>'
            )
            
            return {
                'agent': 'visualizer',
                'viz_type': 'comparison',
                'figure': fig,
                'status': 'success',
            }
        except Exception as e:
            return {
                'agent': 'visualizer',
                'error': str(e),
                'status': 'error',
            }
