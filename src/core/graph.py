import os
from typing import Dict, List

import networkx as nx
import pandas as pd

from core.utils import read_papers_csv


class CitationGraph:
    """
    Build and analyze citation networks using NetworkX.
    """
    
    def __init__(self, papers_csv: str = 'data/papers.csv',
                 edges_csv: str = 'data/citation_edges.csv',
                 graphml_path: str = 'data/citation_network.graphml'):
        """
        Initialize citation graph.
        
        Args:
            papers_csv: Path to papers CSV
            edges_csv: Path to citation edges CSV
            graphml_path: Path to saved GraphML file
        """
        self.papers_df = read_papers_csv(papers_csv)
        self.edges_df = pd.read_csv(edges_csv)
        self.graphml_path = graphml_path
        
        # Load or create graph
        self._load_or_create_graph()
    
    def _load_or_create_graph(self):
        """Load existing graph or create new one."""
        if os.path.exists(self.graphml_path):
            loaded = nx.read_graphml(self.graphml_path)
            # GraphML stores node IDs as strings; normalize back to int when numeric
            relabel_map = {}
            for node in loaded.nodes():
                try:
                    relabel_map[node] = int(node)
                except (TypeError, ValueError):
                    relabel_map[node] = node
            self.G = nx.relabel_nodes(loaded, relabel_map)
        else:
            self._build_graph()
            nx.write_graphml(self.G, self.graphml_path)
    
    def _build_graph(self):
        """Build directed citation graph."""
        self.G = nx.DiGraph()
        
        # Add nodes
        for idx, row in self.papers_df.iterrows():
            self.G.add_node(
                int(row['paper_id']),
                title=str(row['title']),
                arxiv_id=str(row['arxiv_id']),
                published=str(row['published']),
                authors=str(row['authors']),
                categories=str(row['categories'])
            )
        
        # Add edges (source -> target means source cites target)
        for idx, row in self.edges_df.iterrows():
            edge_attrs = {}
            if 'citation_sentence' in self.edges_df.columns and pd.notna(row.get('citation_sentence')):
                edge_attrs['citation_sentence'] = str(row['citation_sentence'])
            if 'weight' in self.edges_df.columns and pd.notna(row.get('weight')):
                edge_attrs['weight'] = float(row['weight'])
            else:
                edge_attrs['weight'] = 1.0
            if 'primary_intent' in self.edges_df.columns and pd.notna(row.get('primary_intent')):
                edge_attrs['primary_intent'] = str(row['primary_intent'])
            if 'is_influential' in self.edges_df.columns and pd.notna(row.get('is_influential')):
                edge_attrs['is_influential'] = bool(row['is_influential'])
            self.G.add_edge(int(row['source']), int(row['target']), **edge_attrs)
    
    def get_graph_stats(self) -> Dict:
        """Get basic graph statistics."""
        return {
            'num_nodes': self.G.number_of_nodes(),
            'num_edges': self.G.number_of_edges(),
            'density': nx.density(self.G),
            'is_dag': nx.is_directed_acyclic_graph(self.G),
        }
    
    def get_centrality_measures(self) -> pd.DataFrame:
        """Compute all centrality measures (with intent-weighted PageRank)."""
        in_degree = nx.in_degree_centrality(self.G)
        out_degree = nx.out_degree_centrality(self.G)
        pagerank = nx.pagerank(self.G, weight='weight')
        betweenness = nx.betweenness_centrality(self.G)
        
        centrality_df = pd.DataFrame({
            'paper_id': list(self.G.nodes()),
            'in_degree': [self.G.in_degree(n) for n in self.G.nodes()],
            'out_degree': [self.G.out_degree(n) for n in self.G.nodes()],
            'in_degree_centrality': [in_degree[n] for n in self.G.nodes()],
            'out_degree_centrality': [out_degree[n] for n in self.G.nodes()],
            'pagerank': [pagerank[n] for n in self.G.nodes()],
            'betweenness_centrality': [betweenness[n] for n in self.G.nodes()],
        })
        
        return centrality_df
    
    def get_top_papers(self, metric: str = 'pagerank', top_k: int = 10) -> List[Dict]:
        """
        Get top papers by metric.
        
        Args:
            metric: 'pagerank', 'in_degree', 'betweenness'
            top_k: Number of top papers
        
        Returns:
            List of paper dictionaries
        """
        if metric == 'pagerank':
            scores = nx.pagerank(self.G, weight='weight')
        elif metric == 'in_degree':
            scores = dict(self.G.in_degree())
        elif metric == 'betweenness':
            scores = nx.betweenness_centrality(self.G)
        else:
            raise ValueError(f"Unknown metric: {metric}")
        
        # Sort and get top
        top_papers = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        
        results = []
        for paper_id, score in top_papers:
            paper = self.papers_df[self.papers_df['paper_id'] == int(paper_id)].iloc[0]
            results.append({
                'paper_id': int(paper_id),
                'title': paper['title'],
                'authors': paper['authors'],
                'published': paper['published'],
                'score': float(score),
                'metric': metric,
            })
        
        return results
    
    def trace_genealogy(self, paper_id: int, depth: int = 3, max_items: int = 10) -> Dict:
        """
        Trace paper genealogy (ancestors and descendants).
        
        Args:
            paper_id: Paper ID to trace
            depth: How many citation hops to trace
            max_items: Maximum number of ancestors/descendants to return (None for all)
        
        Returns:
            Dictionary with ancestors and descendants
        """
        paper_id = int(paper_id)
        
        if paper_id not in self.G.nodes():
            return None
        
        # Get ancestors (papers this cites)
        ancestors = []
        for n in nx.bfs_tree(self.G, source=paper_id, depth_limit=depth):
            if n != paper_id:
                ancestors.append(int(n))
        
        # Get descendants (papers that cite this) - reverse direction
        descendants = []
        reverse_G = self.G.reverse()
        for n in nx.bfs_tree(reverse_G, source=paper_id, depth_limit=depth):
            if n != paper_id:
                descendants.append(int(n))
        
        if max_items is not None:
            ancestors = ancestors[:max_items]
            descendants = descendants[:max_items]

        return {
            'paper_id': paper_id,
            'ancestors': ancestors,
            'descendants': descendants,
        }
    
    def get_communities(self, resolution: float = 1.0) -> Dict[int, int]:
        """
        Detect research communities using Louvain/Leiden modularity optimization.
        
        Args:
            resolution: Resolution parameter for community detection
        
        Returns:
            Dictionary mapping paper_id -> community_id
        """
        from core.analytics import detect_hybrid_communities
        community_map, _, _ = detect_hybrid_communities(
            self.G, self.papers_df, resolution=resolution
        )
        return community_map
    
    def get_shortest_path(self, source_id: int, target_id: int) -> List[int]:
        """
        Get shortest path between two papers in citation network.
        
        Args:
            source_id: Source paper ID
            target_id: Target paper ID
        
        Returns:
            List of paper IDs representing path
        """
        try:
            path = nx.shortest_path(self.G, int(source_id), int(target_id))
            return [int(p) for p in path]
        except nx.NetworkXNoPath:
            return None
    
    def get_paper_neighbors(self, paper_id: int) -> Dict[str, List[int]]:
        """
        Get papers that cite and are cited by a paper.
        
        Args:
            paper_id: Paper ID
        
        Returns:
            Dictionary with 'cites' and 'cited_by' lists
        """
        paper_id = int(paper_id)
        
        if paper_id not in self.G.nodes():
            return None
        
        return {
            'cites': [int(n) for n in self.G.successors(paper_id)],
            'cited_by': [int(n) for n in self.G.predecessors(paper_id)],
        }
    
    def get_connected_component(self, paper_id: int) -> List[int]:
        """Get weakly connected component containing paper."""
        paper_id = int(paper_id)
        component = nx.node_connected_component(self.G.to_undirected(), paper_id)
        return [int(p) for p in component]
