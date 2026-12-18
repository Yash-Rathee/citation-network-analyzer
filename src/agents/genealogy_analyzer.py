import os
import re
from typing import Dict, List, Optional

import pandas as pd

from core.graph import CitationGraph
from core.models import GenealogySynthesizer
from core.utils import read_papers_csv


class GenealogySynthesizerAgent:
    """
    Genealogy analyzer traces paper lineages and creates verified, grounded narratives.
    """
    
    def __init__(self, papers_csv: str = 'data/papers.csv',
                 edges_csv: str = 'data/citation_edges.csv',
                 graphml_path: str = 'data/citation_network.graphml',
                 citations_csv: str = 'data/all_citations.csv',
                 hf_token: Optional[str] = None):
        """
        Initialize genealogy analyzer agent.
        
        Args:
            papers_csv: Path to papers CSV
            edges_csv: Path to edges CSV
            graphml_path: Path to GraphML file
            citations_csv: Path to extracted citations CSV (for citation sentences)
            hf_token: HuggingFace API token (optional)
        """
        self.graph = CitationGraph(
            papers_csv=papers_csv,
            edges_csv=edges_csv,
            graphml_path=graphml_path
        )
        self.synthesizer = GenealogySynthesizer(api_token=hf_token)
        self.papers_df = read_papers_csv(papers_csv)
        self.edges_df = pd.read_csv(edges_csv) if os.path.exists(edges_csv) else pd.DataFrame()
        self.citations_df = pd.read_csv(citations_csv) if os.path.exists(citations_csv) else pd.DataFrame()

    def _get_citation_sentences(self, source_id: int, target_id: int,
                                source_summary: str = '', target_authors: str = '') -> List[str]:
        """Collect citation sentences explaining how source_id cites target_id."""
        sentences: List[str] = []

        # 1. Check edge attribute in graph
        if self.graph.G.has_edge(source_id, target_id):
            edge_sent = self.graph.G[source_id][target_id].get('citation_sentence')
            if edge_sent and str(edge_sent).strip():
                sentences.append(str(edge_sent).strip())

        # 2. Check citation_edges.csv
        if not self.edges_df.empty and 'citation_sentence' in self.edges_df.columns:
            matched_edges = self.edges_df[
                (self.edges_df['source'] == source_id) & (self.edges_df['target'] == target_id)
            ]
            for val in matched_edges['citation_sentence'].dropna():
                s = str(val).strip()
                if s and s not in sentences:
                    sentences.append(s)

        # 3. Check all_citations.csv
        if not self.citations_df.empty and 'cited_paper_id' in self.citations_df.columns:
            matched = self.citations_df[
                (self.citations_df['source_paper_id'] == source_id)
                & (self.citations_df['cited_paper_id'] == target_id)
            ]
            for col in ('citation_sentence', 'context', 'text_snippet'):
                if col in matched.columns:
                    for val in matched[col].dropna():
                        s = str(val).strip()
                        if s and s not in sentences:
                            sentences.append(s)

        # 4. Extract containing sentence from citing paper's abstract if it mentions target author surname
        if not sentences and source_summary and target_authors:
            first_author = str(target_authors).split(',')[0].strip()
            surname = first_author.split()[-1] if first_author else ''
            if surname and len(surname) > 2:
                for sent in re.split(r'(?<=[.!?])\s+', str(source_summary)):
                    if re.search(rf'\b{re.escape(surname)}\b', sent, re.IGNORECASE):
                        sentences.append(sent.strip())

        return sentences

    def _build_paper_record(self, row: pd.Series, citation_sentences: Optional[List[str]] = None) -> Dict:
        """Build a grounded paper dictionary including abstract and citation sentences."""
        summary = '' if pd.isna(row.get('summary')) else str(row.get('summary'))
        return {
            'paper_id': int(row['paper_id']),
            'title': str(row['title']),
            'authors': str(row['authors']),
            'published': str(row['published']),
            'summary': summary,
            'citation_sentences': citation_sentences or [],
        }
    
    def execute(self, paper_id: int, depth: int = 3, max_items: int = 8) -> Dict:
        """
        Execute grounded genealogy analysis and verification for a paper.
        
        Args:
            paper_id: Paper ID
            depth: Hop depth of genealogy to trace
            max_items: Maximum ancestors/descendants to include
        
        Returns:
            Dictionary with genealogy information, grounded narrative, and verification report
        """
        genealogy = self.graph.trace_genealogy(paper_id, depth=depth, max_items=max_items)
        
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
        target_record = self._build_paper_record(paper_info)
        
        # Get ancestor details (papers that paper_id cites)
        ancestors = []
        for anc_id in genealogy['ancestors']:
            anc_paper = self.papers_df[self.papers_df['paper_id'] == anc_id]
            if len(anc_paper) > 0:
                anc_row = anc_paper.iloc[0]
                cit_sents = self._get_citation_sentences(
                    source_id=int(paper_id),
                    target_id=int(anc_id),
                    source_summary=target_record['summary'],
                    target_authors=str(anc_row['authors']),
                )
                ancestors.append(self._build_paper_record(anc_row, cit_sents))
        
        # Get descendant details (papers that cite paper_id)
        descendants = []
        for desc_id in genealogy['descendants']:
            desc_paper = self.papers_df[self.papers_df['paper_id'] == desc_id]
            if len(desc_paper) > 0:
                desc_row = desc_paper.iloc[0]
                desc_summary = '' if pd.isna(desc_row.get('summary')) else str(desc_row.get('summary'))
                cit_sents = self._get_citation_sentences(
                    source_id=int(desc_id),
                    target_id=int(paper_id),
                    source_summary=desc_summary,
                    target_authors=target_record['authors'],
                )
                descendants.append(self._build_paper_record(desc_row, cit_sents))
        
        # Generate grounded narrative + AURA-style verification
        synth_result = self.synthesizer.synthesize_and_verify_genealogy(
            target_record,
            ancestors,
            descendants,
        )
        
        return {
            'agent': 'genealogy_analyzer',
            'paper_id': paper_id,
            'paper': target_record,
            'ancestors': ancestors,
            'descendants': descendants,
            'narrative': synth_result['narrative'],
            'verification': synth_result['verification'],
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
