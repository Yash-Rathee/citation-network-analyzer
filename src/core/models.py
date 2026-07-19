import re
from typing import List, Dict
from transformers import pipeline
import requests
import json


class CitationExtractor:
    """
    Extract citations from paper abstracts using pattern matching and NER.
    """
    
    def __init__(self):
        """Initialize citation extractor."""
        self.known_authors = {
            'Vaswani': 2017,
            'Devlin': 2018,
            'Radford': 2018,
            'Brown': 2020,
            'Touvron': 2023,
            'Dosovitskii': 2020,
            'He': 2015,
            'LeCun': 2015,
            'Hinton': 2012,
            'Krizhevsky': 2012,
        }
    
    def extract_citations(self, text: str) -> List[Dict]:
        """
        Extract citations from text.
        
        Args:
            text: Input text (abstract)
        
        Returns:
            List of citation dictionaries with author and year
        """
        citations = []
        
        # Pattern 1: Author Year format
        author_year_pattern = r'([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*(?:\s+et\s+al)?)\s+(\d{4})'
        matches = re.finditer(author_year_pattern, text)
        
        for match in matches:
            author, year = match.groups()
            citations.append({
                'author': author.strip(),
                'year': int(year),
                'pattern': 'author_year',
                'text_snippet': match.group()
            })
        
        # Pattern 2: Known papers
        for author, typical_year in self.known_authors.items():
            if author in text:
                # Try to find year near author name
                year_match = re.search(f'{author}.*?(\\d{{4}})', text)
                year = int(year_match.group(1)) if year_match else typical_year
                
                citations.append({
                    'author': author,
                    'year': year,
                    'pattern': 'known_paper',
                    'text_snippet': author
                })
        
        # Remove duplicates
        seen = set()
        unique_citations = []
        for c in citations:
            key = (c['author'], c['year'])
            if key not in seen:
                seen.add(key)
                unique_citations.append(c)
        
        return unique_citations
    
    def extract_from_paper(self, paper_dict: Dict) -> Dict:
        """
        Extract citations from paper dictionary.
        
        Args:
            paper_dict: Paper with 'title' and 'summary' keys
        
        Returns:
            Paper dict with 'citations' key added
        """
        text = f"{paper_dict.get('title', '')} {paper_dict.get('summary', '')}"
        citations = self.extract_citations(text)
        
        paper_dict['citations'] = citations
        return paper_dict
    
    def batch_extract(self, papers: List[Dict]) -> List[Dict]:
        """Extract citations from multiple papers."""
        return [self.extract_from_paper(p) for p in papers]


class GenealogySynthesizer:
    """
    Synthesize genealogy narratives using HuggingFace Inference API.
    """
    
    def __init__(self, api_token: str = None):
        """
        Initialize genealogy synthesizer.
        
        Args:
            api_token: HuggingFace API token (optional for public models)
        """
        self.api_token = api_token
        self.api_url = "https://api-inference.huggingface.co/models/mistralai/Mistral-7B-Instruct-v0.1"
    
    def _call_hf_api(self, prompt: str, max_tokens: int = 150) -> str:
        """Call HuggingFace Inference API."""
        headers = {}
        if self.api_token:
            headers["Authorization"] = f"Bearer {self.api_token}"
        
        payload = {
            "inputs": prompt,
            "parameters": {
                "max_length": max_tokens,
                "temperature": 0.7,
            }
        }
        
        try:
            response = requests.post(self.api_url, headers=headers, json=payload, timeout=30)
            result = response.json()
            
            if isinstance(result, list) and len(result) > 0:
                return result[0].get('generated_text', '').replace(prompt, '').strip()
            return None
        except Exception as e:
            print(f"API Error: {e}")
            return None
    
    def synthesize_genealogy(self, paper_title: str, 
                            ancestors_titles: List[str],
                            descendants_titles: List[str]) -> str:
        """
        Create narrative describing paper genealogy.
        
        Args:
            paper_title: Main paper title
            ancestors_titles: List of cited paper titles
            descendants_titles: List of papers that cite this
        
        Returns:
            Narrative text
        """
        ancestors_text = ', '.join(ancestors_titles[:3]) if ancestors_titles else 'foundational work'
        descendants_text = ', '.join(descendants_titles[:3]) if descendants_titles else 'recent research'
        
        prompt = f"""Provide a brief 2-3 sentence narrative about the intellectual lineage of this paper:
        
Paper: {paper_title}
Builds upon: {ancestors_text}
Cited by: {descendants_text}

Narrative:"""
        
        # Try API call, fallback to template
        narrative = self._call_hf_api(prompt)
        
        if not narrative:
            # Fallback template
            narrative = f"This paper builds on {ancestors_text} and influences {descendants_text}."
        
        return narrative
    
    def extract_key_insights(self, paper_summary: str, max_insights: int = 3) -> List[str]:
        """Extract key insights from paper summary."""
        prompt = f"""Extract {max_insights} key insights from this paper summary in bullet points:

{paper_summary[:500]}

Key insights:"""
        
        result = self._call_hf_api(prompt, max_tokens=200)
        
        if not result:
            # Fallback: extract sentences
            sentences = paper_summary.split('.')
            return [s.strip() for s in sentences[:max_insights] if s.strip()]
        
        # Parse bullet points
        insights = [line.strip() for line in result.split('\n') if line.strip().startswith('-')]
        return insights[:max_insights] if insights else [result]
    
    def generate_summary(self, papers_list: List[Dict]) -> str:
        """Generate summary of multiple papers."""
        if not papers_list:
            return "No papers provided."
        
        titles = [p.get('title', 'Unknown') for p in papers_list[:3]]
        titles_text = ', '.join(titles)
        
        prompt = f"""Summarize these {len(papers_list)} papers in a single sentence:
        
Papers: {titles_text}
{"..." if len(papers_list) > 3 else ""}

Summary:"""
        
        summary = self._call_hf_api(prompt, max_tokens=100)
        return summary if summary else f"Collection of {len(papers_list)} related papers"