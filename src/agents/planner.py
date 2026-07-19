from typing import Dict, List
import json


class PlannerAgent:
    """
    Planner agent decides the workflow strategy based on user query.
    Routes tasks to appropriate agents.
    """
    
    def __init__(self):
        """Initialize planner agent."""
        self.strategies = {
            'search': ['searcher', 'citation_extractor', 'graph_builder', 'visualizer'],
            'genealogy': ['searcher', 'genealogy_analyzer', 'visualizer'],
            'community': ['graph_builder', 'visualizer'],
            'metrics': ['graph_builder', 'visualizer'],
            'full_analysis': ['searcher', 'citation_extractor', 'graph_builder', 'genealogy_analyzer', 'visualizer'],
        }
    
    def plan(self, query: str) -> Dict:
        """
        Analyze query and return execution plan.
        
        Args:
            query: User query string
        
        Returns:
            Dictionary with strategy and workflow
        """
        query_lower = query.lower()
        
        # Detect intent
        strategy = self._detect_strategy(query_lower)
        
        plan = {
            'strategy': strategy,
            'agents': self.strategies[strategy],
            'query': query,
            'metadata': self._extract_metadata(query_lower),
        }
        
        return plan
    
    def _detect_strategy(self, query: str) -> str:
        """Detect which strategy to use."""
        # Genealogy queries
        if any(word in query for word in ['lineage', 'genealogy', 'history', 'evolution', 'trace', 'ancestor', 'descendant']):
            return 'genealogy'
        
        # Community/clustering queries
        if any(word in query for word in ['community', 'cluster', 'group', 'subcommunity', 'network communities']):
            return 'community'
        
        # Metrics queries
        if any(word in query for word in ['metric', 'influence', 'centrality', 'ranking', 'score', 'impact']):
            return 'metrics'
        
        # Full analysis
        if any(word in query for word in ['analyze', 'analysis', 'comprehensive', 'full', 'complete', 'deep dive']):
            return 'full_analysis'
        
        # Default to search
        return 'search'
    
    def _extract_metadata(self, query: str) -> Dict:
        """Extract metadata from query."""
        metadata = {
            'include_visualization': True,
            'include_metrics': True,
            'depth': 2,
        }
        
        # Extract depth
        if 'deep' in query or 'detailed' in query:
            metadata['depth'] = 3
        elif 'quick' in query or 'fast' in query:
            metadata['depth'] = 1
        
        # Extract options
        if 'no visual' in query or 'without graph' in query:
            metadata['include_visualization'] = False
        
        if 'no metric' in query or 'without score' in query:
            metadata['include_metrics'] = False
        
        return metadata
    
    def get_workflow(self, strategy: str) -> List[str]:
        """Get list of agents for strategy."""
        return self.strategies.get(strategy, self.strategies['search'])
    
    def validate_plan(self, plan: Dict) -> bool:
        """Validate that plan is executable."""
        if 'strategy' not in plan or 'agents' not in plan:
            return False
        
        if plan['strategy'] not in self.strategies:
            return False
        
        if plan['agents'] != self.strategies[plan['strategy']]:
            return False
        
        return True