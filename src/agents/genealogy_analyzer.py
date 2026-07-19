from typing import Dict, List
from core.graph import CitationGraph
from core.models import GenealogySynthesizer
import pandas as pd


class GenealogySynthesizerAgent:
    """
    Genealogy analyzer traces paper lineages and creates narratives.
    """
    
    def __init__(self, papers_csv: str = 'data/papers.csv',
                 edges_csv: str = 'data/citation_edges.csv',
                 graphml_path: str = 'data/citation_network.graphml',
                 hf_token: str = None):
        """
        Initialize genealogy analyzer agent.
        
        Args:
            papers_csv: Path to papers CSV
            edges_csv: Path to edges CSV
            graphml_path: Path to GraphML file
            hf_token: HuggingFace API token (optional)
        """
        self.graph = CitationGraph(
            papers_csv=papers_csv,
            edges_csv=edges_csv,
            graphml_path=graphml_path
        )
        self.synthesizer = GenealogySynthesizer(api_token=hf_token)
        self.papers_df = pd.read_csv(papers_csv)
    
    def execute(self, paper_id: int, depth: int = 3) -> Dict:
        """
        Execute genealogy analysis for paper.
        
        Args:
            paper_id: Paper ID
            depth: Depth of genealogy to trace
        
        Returns:
            Dictionary with genealogy information
        """
        genealogy = self.graph.trace_genealogy(paper_id, depth=depth)
        
        if not genealogy:
            return {
                'agent': 'genealogy_analyzer',
                'paper_id': paper_id,
                'status': 'not_found',
            }
        
        # Get paper info
        paper = self.papers_df[self.papers_df['paper_id'] == paper_id]
        if len(paper) == 0:
            return {
                'agent': 'genealogy_analyzer',
                'paper_id': paper_id,
                'status': 'not_found',
            }
        
        paper_info = paper.iloc[0]
        
        # Get ancestor and descendant details
        ancestors = []
        for anc_id in genealogy['ancestors']:
            anc_paper = self.papers_df[self.papers_df['paper_id'] == anc_id]
            if len(anc_paper) > 0:
                ancestors.append({
                    'paper_id': anc_id,
                    'title': anc_paper.iloc[0]['title'],
                    'authors': anc_paper.iloc[0]['authors'],
                    'published': anc_paper.iloc[0]['published'],
                })
        
        descendants = []
        for desc_id in genealogy['descendants']:
            desc_paper = self.papers_df[self.papers_df['paper_id'] == desc_id]
            if len(desc_paper) > 0:
                descendants.append({
                    'paper_id': desc_id,
                    'title': desc_paper.iloc[0]['title'],
                    'authors': desc_paper.iloc[0]['authors'],
                    'published': desc_paper.iloc[0]['published'],
                })
        
        # Generate narrative
        ancestor_titles = [a['title'] for a in ancestors]
        descendant_titles = [d['title'] for d in descendants]
        narrative = self.synthesizer.synthesize_genealogy(
            paper_info['title'],
            ancestor_titles,
            descendant_titles
        )
        
        return {
            'agent': 'genealogy_analyzer',
            'paper_id': paper_id,
            'paper': {
                'title': paper_info['title'],
                'authors': paper_info['authors'],
                'published': paper_info['published'],
            },
            'ancestors': ancestors,
            'descendants': descendants,
            'narrative': narrative,
            'status': 'success',
        }
    
    def trace_lineage(self, paper_id: int, direction: str = 'both', depth: int = 3) -> Dict:
        """
        Trace lineage in specific direction.
        
        Args:
            paper_id: Paper ID
            direction: 'ancestors', 'descendants', or 'both'
            depth: Depth to trace
        
        Returns:
            Dictionary with lineage information
        """
        genealogy = self.graph.trace_genealogy(paper_id, depth=depth)
        
        if not genealogy:
            return {
                'agent': 'genealogy_analyzer',
                'paper_id': paper_id,
                'status': 'not_found',
            }
        
        result = {
            'agent': 'genealogy_analyzer',
            'paper_id': paper_id,
            'status': 'success',
        }
        
        if direction in ['ancestors', 'both']:
            ancestors = []
            for anc_id in genealogy['ancestors']:
                paper = self.papers_df[self.papers_df['paper_id'] == anc_id]
                if len(paper) > 0:
                    ancestors.append({
                        'paper_id': anc_id,
                        'title': paper.iloc[0]['title'],
                        'authors': paper.iloc[0]['authors'],
                        'published': paper.iloc[0]['published'],
                    })
            result['ancestors'] = ancestors
        
        if direction in ['descendants', 'both']:
            descendants = []
            for desc_id in genealogy['descendants']:
                paper = self.papers_df[self.papers_df['paper_id'] == desc_id]
                if len(paper) > 0:
                    descendants.append({
                        'paper_id': desc_id,
                        'title': paper.iloc[0]['title'],
                        'authors': paper.iloc[0]['authors'],
                        'published': paper.iloc[0]['published'],
                    })
            result['descendants'] = descendants
        
        return result
    
    def get_influence_trajectory(self, paper_id: int) -> Dict:
        """
        Get how paper has influenced research over time.
        
        Args:
            paper_id: Paper ID
        
        Returns:
            Dictionary with influence trajectory
        """
        descendants = self.graph.trace_genealogy(paper_id, depth=5).get('descendants', [])
        
        if not descendants:
            return {
                'agent': 'genealogy_analyzer',
                'paper_id': paper_id,
                'influence_trajectory': [],
                'status': 'no_descendants',
            }
        
        # Get descendant papers and their years
        trajectory = []
        for desc_id in descendants:
            paper = self.papers_df[self.papers_df['paper_id'] == desc_id]
            if len(paper) > 0:
                trajectory.append({
                    'year': pd.to_datetime(paper.iloc[0]['published']).year,
                    'title': paper.iloc[0]['title'],
                    'paper_id': desc_id,
                })
        
        # Sort by year
        trajectory.sort(key=lambda x: x['year'])
        
        return {
            'agent': 'genealogy_analyzer',
            'paper_id': paper_id,
            'influence_trajectory': trajectory,
            'num_descendants': len(trajectory),
            'year_span': f"{trajectory[0]['year']}-{trajectory[-1]['year']}" if trajectory else 'N/A',
            'status': 'success',
        }
    
    def compare_genealogies(self, paper_ids: List[int]) -> Dict:
        """
        Compare genealogies of multiple papers.
        
        Args:
            paper_ids: List of paper IDs
        
        Returns:
            Dictionary with comparison
        """
        genealogies = {}
        
        for pid in paper_ids:
            gen = self.graph.trace_genealogy(pid, depth=2)
            genealogies[pid] = {
                'num_ancestors': len(gen['ancestors']) if gen else 0,
                'num_descendants': len(gen['descendants']) if gen else 0,
            }
        
        return {
            'agent': 'genealogy_analyzer',
            'papers_compared': paper_ids,
            'genealogies': genealogies,
            'status': 'success',
        }