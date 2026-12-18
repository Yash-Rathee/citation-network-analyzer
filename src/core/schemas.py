"""
Pydantic v2 data models for citegraph / Citation Network Analyzer.
"""

from typing import List, Literal, Optional

from pydantic import BaseModel, Field

EdgeIntent = Literal["methodology", "result", "background", "unknown"]
NliLabel = Literal["supports", "contrasting", "neutral"]


class Paper(BaseModel):
    paper_id: int
    arxiv_id: str
    s2_paper_id: Optional[str] = None
    openalex_id: Optional[str] = None
    title: str
    authors: str = "Unknown"
    published: str
    year: Optional[int] = None
    summary: str = ""
    categories: str = "cs.CL"
    url: str = ""
    specter2_embedding: Optional[List[float]] = None


class CitationEdge(BaseModel):
    source: int
    target: int
    source_arxiv_id: Optional[str] = None
    target_arxiv_id: Optional[str] = None
    is_influential: bool = False
    intents: List[str] = Field(default_factory=list)
    primary_intent: EdgeIntent = "background"
    contexts: List[str] = Field(default_factory=list)
    citation_sentence: str = ""
    nli_label: NliLabel = "neutral"
    nli_score: float = 0.0
    weight: float = 1.0
    source_api: str = "semantic_scholar"


class CrawlConfig(BaseModel):
    seed_arxiv_id: str = "1706.03762"
    hops: int = Field(default=2, ge=1, le=3)
    max_papers: int = Field(default=2500, ge=10, le=10000)
    per_page_limit: int = Field(default=100, ge=1, le=500)
    max_edges_per_node: int = Field(default=500, ge=1, le=2000)
    fetch_specter2: bool = True
    use_openalex: bool = True
    resume: bool = True
    db_path: str = "data/crawl_cache.sqlite"
    s2_api_key: Optional[str] = None
    openalex_mailto: Optional[str] = None


class CommunitySummary(BaseModel):
    community_id: int
    label: str
    keywords: List[str] = Field(default_factory=list)
    size: int
    avg_pagerank: float = 0.0
    top_paper_ids: List[int] = Field(default_factory=list)


class ReadingPathItem(BaseModel):
    step: int
    paper_id: int
    title: str
    authors: str
    published: str
    pagerank: float = 0.0
    betweenness: float = 0.0
    rationale: str


class LinkPredictionMetrics(BaseModel):
    method: str
    auc: float
    hits_at_10: float
    hits_at_20: float
    num_test_edges: int


class EvalMetrics(BaseModel):
    meaningful: bool = True
    warning: Optional[str] = None
    num_papers: int = 0
    num_edges: int = 0
    community_nmi: Optional[float] = None
    community_ari: Optional[float] = None
    community_modularity: Optional[float] = None
    retrieval_recall_at_5: Optional[float] = None
    retrieval_recall_at_10: Optional[float] = None
    link_prediction: List[LinkPredictionMetrics] = Field(default_factory=list)
