"""
Configuration module for Citation Network Analyzer.
Settings can be overridden via environment variables.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# ============================================================================
# Project Paths
# ============================================================================

PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = Path(os.getenv('DATA_DIR', PROJECT_ROOT / 'data'))
PREBUILT_DIR = PROJECT_ROOT / 'data' / 'prebuilt'
NOTEBOOKS_DIR = PROJECT_ROOT / 'notebooks'

# Create data directory if it doesn't exist
DATA_DIR.mkdir(exist_ok=True)


def _resolve_data_file(env_var: str, filename: str) -> Path:
    """Resolve data file from env/DATA_DIR, falling back to data/prebuilt if present."""
    override = os.getenv(env_var)
    if override:
        return Path(override)
    primary = DATA_DIR / filename
    if primary.exists():
        return primary
    prebuilt = PREBUILT_DIR / filename
    if prebuilt.exists():
        return prebuilt
    return primary


# ============================================================================
# Data File Paths
# ============================================================================

PAPERS_CSV = _resolve_data_file('PAPERS_CSV', 'papers.csv')
CITATION_EDGES_CSV = _resolve_data_file('EDGES_CSV', 'citation_edges.csv')
ALL_CITATIONS_CSV = _resolve_data_file('ALL_CITATIONS_CSV', 'all_citations.csv')
CITATION_STATS_JSON = _resolve_data_file('CITATION_STATS_JSON', 'citation_stats.json')
PAPER_METRICS_CSV = _resolve_data_file('PAPER_METRICS_CSV', 'paper_metrics.csv')
CITATION_FLOWS_CSV = _resolve_data_file('CITATION_FLOWS_CSV', 'citation_flows.csv')
GENEALOGY_INFO_CSV = _resolve_data_file('GENEALOGY_INFO_CSV', 'genealogy_info.csv')

FAISS_INDEX_PATH = _resolve_data_file('FAISS_INDEX', 'faiss.index')
GRAPHML_PATH = _resolve_data_file('GRAPHML_PATH', 'citation_network.graphml')

# ============================================================================
# NLP & Embeddings
# ============================================================================

# HuggingFace model for text embeddings
EMBEDDING_MODEL = os.getenv('EMBEDDING_MODEL', 'all-MiniLM-L6-v2')

# Alternative options:
# - 'all-mpnet-base-v2' (larger, slower, better quality)
# - 'all-distilroberta-v1' (smaller, faster)
# - 'paraphrase-MiniLM-L6-v2' (specialized for paraphrase detection)

# ============================================================================
# LLM & API
# ============================================================================

# HuggingFace API token (optional, for genealogy synthesis)
HF_API_TOKEN = os.getenv('HF_API_TOKEN', None)

# LLM model for genealogy synthesis via HF Inference API
LLM_MODEL = os.getenv('LLM_MODEL', 'mistralai/Mistral-7B-Instruct-v0.1')

# Optional cross-encoder NLI model for contrasting-edge detection (empty disables NLI download)
NLI_MODEL = os.getenv('NLI_MODEL', 'cross-encoder/nli-deberta-v3-small')
USE_NLI = os.getenv('USE_NLI', 'false').lower() == 'true'

# ============================================================================
# Retrieval Settings
# ============================================================================

# Number of results for semantic search
TOP_K_SEARCH = int(os.getenv('TOP_K_SEARCH', 10))

# FAISS search parameters
FAISS_NPROBE = int(os.getenv('FAISS_NPROBE', 8))

# ============================================================================
# Graph Settings
# ============================================================================

# Graph layout algorithm for visualization
GRAPH_LAYOUT = os.getenv('GRAPH_LAYOUT', 'spring')
# Options: 'spring', 'circular', 'kamada_kawai'

# Graph layout parameters
GRAPH_K = float(os.getenv('GRAPH_K', 0.5))  # spring layout parameter
GRAPH_ITERATIONS = int(os.getenv('GRAPH_ITERATIONS', 50))
GRAPH_SEED = int(os.getenv('GRAPH_SEED', 42))

# ============================================================================
# Genealogy Analysis
# ============================================================================

# Depth for tracing genealogy (ancestors/descendants)
GENEALOGY_DEPTH = int(os.getenv('GENEALOGY_DEPTH', 3))

# Maximum ancestors/descendants to show
MAX_GENEALOGY_ITEMS = int(os.getenv('MAX_GENEALOGY_ITEMS', 5))

# ============================================================================
# Visualization
# ============================================================================

# Streamlit theme
STREAMLIT_THEME = os.getenv('STREAMLIT_THEME', 'dark')
# Options: 'dark', 'light'

# Plot colors
PLOT_HEIGHT = int(os.getenv('PLOT_HEIGHT', 700))
PLOT_HEIGHT_SMALL = int(os.getenv('PLOT_HEIGHT_SMALL', 500))

# ============================================================================
# Community Detection
# ============================================================================

# Community detection algorithm
COMMUNITY_ALGORITHM = os.getenv('COMMUNITY_ALGORITHM', 'greedy_modularity')
# Options: 'greedy_modularity'

# ============================================================================
# Performance
# ============================================================================

# Batch size for embedding generation
EMBEDDING_BATCH_SIZE = int(os.getenv('EMBEDDING_BATCH_SIZE', 32))

# Show progress bars
SHOW_PROGRESS = os.getenv('SHOW_PROGRESS', 'true').lower() == 'true'

# ============================================================================
# Logging
# ============================================================================

# Log level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
LOG_LEVEL = os.getenv('LOG_LEVEL', 'INFO')

# ============================================================================
# Streamlit Configuration
# ============================================================================

# Max upload file size (MB)
STREAMLIT_MAX_UPLOAD_SIZE = int(os.getenv('STREAMLIT_MAX_UPLOAD_SIZE', 200))

# Cache settings
CACHE_EXPIRE_HOURS = int(os.getenv('CACHE_EXPIRE_HOURS', 24))

# ============================================================================
# Data Sources
# ============================================================================

# arXiv search categories for data collection
ARXIV_CATEGORIES = [
    'cs.AI',      # Artificial Intelligence
    'cs.LG',      # Machine Learning
    'cs.NE',      # Neural and Evolutionary Computing
]

# Number of papers to fetch per category
PAPERS_PER_CATEGORY = int(os.getenv('PAPERS_PER_CATEGORY', 50))

# ============================================================================
# Validation
# ============================================================================

def validate_config():
    """Validate configuration and raise errors if critical settings missing."""
    if not EMBEDDING_MODEL:
        raise ValueError("EMBEDDING_MODEL not configured")
    
    if GRAPH_LAYOUT not in ['spring', 'circular', 'kamada_kawai']:
        raise ValueError(f"Invalid GRAPH_LAYOUT: {GRAPH_LAYOUT}")
    
    if STREAMLIT_THEME not in ['dark', 'light']:
        raise ValueError(f"Invalid STREAMLIT_THEME: {STREAMLIT_THEME}")
    
    return True


# Validate on import
try:
    validate_config()
except ValueError as e:
    import warnings
    warnings.warn(f"Config validation warning: {e}")

# ============================================================================
# Debug Info
# ============================================================================

if __name__ == '__main__':
    print("Citation Network Analyzer - Configuration")
    print("=" * 60)
    print(f"Project Root: {PROJECT_ROOT}")
    print(f"Data Directory: {DATA_DIR}")
    print(f"Embedding Model: {EMBEDDING_MODEL}")
    print(f"LLM Model: {LLM_MODEL}")
    print(f"Graph Layout: {GRAPH_LAYOUT}")
    print(f"Streamlit Theme: {STREAMLIT_THEME}")
    print(f"Genealogy Depth: {GENEALOGY_DEPTH}")
    print(f"Top K Search: {TOP_K_SEARCH}")
    print("=" * 60)