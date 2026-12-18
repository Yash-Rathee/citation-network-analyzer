import re
from datetime import datetime
from typing import Dict, List

import pandas as pd


def read_papers_csv(path) -> pd.DataFrame:
    """Read paper identifiers as text, preserving significant trailing zeros."""
    return pd.read_csv(path, dtype={"arxiv_id": str})


def load_papers(csv_path: str = 'data/papers.csv') -> pd.DataFrame:
    """Load papers from CSV."""
    df = read_papers_csv(csv_path)
    df['published'] = pd.to_datetime(df['published'])
    return df


def load_edges(csv_path: str = 'data/citation_edges.csv') -> pd.DataFrame:
    """Load citation edges from CSV."""
    return pd.read_csv(csv_path)


def load_metrics(csv_path: str = 'data/paper_metrics.csv') -> pd.DataFrame:
    """Load computed metrics from CSV."""
    return pd.read_csv(csv_path)


def normalize_text(text: str) -> str:
    """
    Normalize text for processing.
    
    Args:
        text: Input text
    
    Returns:
        Normalized text
    """
    if not text:
        return ""
    
    # Remove extra whitespace
    text = ' '.join(text.split())
    
    # Remove special characters but keep basic punctuation
    text = re.sub(r'[^\w\s\-\.\,\:]', '', text)
    
    return text.strip()


def clean_title(title: str) -> str:
    """Clean paper title."""
    title = normalize_text(title)
    # Remove common arxiv prefixes
    title = re.sub(r'^\[.*?\]\s*', '', title)
    return title


def clean_authors(authors_str: str, max_authors: int = 3) -> str:
    """
    Clean and truncate authors string.
    
    Args:
        authors_str: Authors string
        max_authors: Maximum number of authors to show
    
    Returns:
        Cleaned authors string
    """
    if not authors_str:
        return "Unknown"
    
    authors = [a.strip() for a in authors_str.split(',')]
    if len(authors) > max_authors:
        authors = authors[:max_authors] + ['et al.']
    
    return ', '.join(authors)


def extract_year(date_str: str) -> int:
    """Extract year from date string."""
    try:
        if isinstance(date_str, str):
            return int(date_str.split('-')[0])
        return date_str.year
    except Exception:
        return 0


def format_date(date_str: str, fmt: str = '%b %d, %Y') -> str:
    """Format date string."""
    try:
        if isinstance(date_str, str):
            date = pd.to_datetime(date_str)
        else:
            date = date_str
        return date.strftime(fmt)
    except Exception:
        return str(date_str)


def truncate_text(text: str, max_length: int = 300, suffix: str = '...') -> str:
    """Truncate text to max length."""
    if len(text) <= max_length:
        return text
    
    # Try to cut at word boundary
    truncated = text[:max_length]
    last_space = truncated.rfind(' ')
    
    if last_space > max_length * 0.8:  # Only if space is close
        truncated = text[:last_space]
    
    return truncated + suffix


def paper_to_display_dict(paper: Dict) -> Dict:
    """Convert paper dict to display format."""
    return {
        'ID': paper.get('paper_id', 'N/A'),
        'Title': clean_title(paper.get('title', 'Unknown')),
        'Authors': clean_authors(paper.get('authors', '')),
        'Year': extract_year(paper.get('published', '')),
        'Published': format_date(paper.get('published', '')),
        'Summary': truncate_text(paper.get('summary', ''), max_length=300),
        'Link': paper.get('url', ''),
    }


def compute_influence_score(metrics: Dict) -> float:
    """
    Compute normalized influence score from metrics.
    
    Args:
        metrics: Dictionary with 'pagerank', 'in_degree' etc.
    
    Returns:
        Normalized influence score (0-1)
    """
    # Combine multiple metrics
    pagerank = metrics.get('pagerank', 0)
    in_degree_norm = metrics.get('in_degree_centrality', 0)
    betweenness = metrics.get('betweenness_centrality', 0)
    
    # Weighted average
    score = 0.5 * pagerank + 0.3 * in_degree_norm + 0.2 * betweenness
    
    return min(1.0, max(0.0, score))


def get_time_since(date_str: str) -> str:
    """Get human-readable time since date."""
    try:
        if isinstance(date_str, str):
            date = pd.to_datetime(date_str)
        else:
            date = date_str
        
        delta = datetime.now() - date
        
        if delta.days == 0:
            return "Today"
        elif delta.days == 1:
            return "Yesterday"
        elif delta.days < 7:
            return f"{delta.days} days ago"
        elif delta.days < 30:
            weeks = delta.days // 7
            return f"{weeks} week{'s' if weeks > 1 else ''} ago"
        elif delta.days < 365:
            months = delta.days // 30
            return f"{months} month{'s' if months > 1 else ''} ago"
        else:
            years = delta.days // 365
            return f"{years} year{'s' if years > 1 else ''} ago"
    except Exception:
        return str(date_str)


def batch_normalize_papers(papers: List[Dict]) -> List[Dict]:
    """Normalize multiple papers."""
    return [paper_to_display_dict(p) for p in papers]


def safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    """Safe division with default."""
    try:
        return numerator / denominator if denominator != 0 else default
    except Exception:
        return default
