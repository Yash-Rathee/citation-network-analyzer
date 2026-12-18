"""
Real citation data crawler with SQLite caching and rate-limit handling.
Sources:
  1. Semantic Scholar Graph API (isInfluential, intents, contexts, embedding.specter_v2)
  2. OpenAlex Works API (referenced_works)
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests

from core.schemas import CrawlConfig

S2_BASE = "https://api.semanticscholar.org/graph/v1/paper"
S2_PAPER_FIELDS = (
    "paperId,externalIds,title,authors,year,publicationDate,abstract,"
    "fieldsOfStudy,url,citationCount"
)
S2_EDGE_FIELDS = f"isInfluential,intents,contexts,{S2_PAPER_FIELDS}"
OPENALEX_BASE = "https://api.openalex.org/works"


def strip_arxiv_version(arxiv_id: str) -> str:
    """Normalize arXiv IDs by stripping trailing version suffixes (e.g. v1)."""
    return re.sub(r"v\d+$", "", str(arxiv_id).strip())


def compute_edge_weight(intents: List[str], is_influential: bool) -> float:
    """Compute intent- and influence-weighted edge weight."""
    lowered = {str(i).lower() for i in (intents or [])}
    if "methodology" in lowered or "method" in lowered:
        base = 2.0
    elif "result" in lowered:
        base = 1.5
    elif "background" in lowered:
        base = 1.0
    else:
        base = 1.0
    return base * (1.5 if is_influential else 1.0)


def primary_intent_from_list(intents: List[str]) -> str:
    lowered = {str(i).lower() for i in (intents or [])}
    if "methodology" in lowered or "method" in lowered:
        return "methodology"
    if "result" in lowered:
        return "result"
    if "background" in lowered:
        return "background"
    return "unknown"


class CitationCache:
    """SQLite cache for crawled papers, edges, and SPECTER2 embeddings."""

    def __init__(self, db_path: str = "data/crawl_cache.sqlite"):
        self.db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(db_path)
        self._init_schema()

    def _init_schema(self):
        cur = self.conn.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS papers (
                arxiv_id TEXT PRIMARY KEY,
                s2_paper_id TEXT,
                openalex_id TEXT,
                title TEXT NOT NULL,
                authors TEXT,
                published TEXT,
                summary TEXT,
                categories TEXT,
                url TEXT,
                specter2_json TEXT,
                fetched_at REAL
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS edges (
                source_arxiv_id TEXT NOT NULL,
                target_arxiv_id TEXT NOT NULL,
                is_influential INTEGER DEFAULT 0,
                intents_json TEXT DEFAULT '[]',
                contexts_json TEXT DEFAULT '[]',
                citation_sentence TEXT DEFAULT '',
                weight REAL DEFAULT 1.0,
                source_api TEXT DEFAULT 'semantic_scholar',
                PRIMARY KEY (source_arxiv_id, target_arxiv_id)
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS expanded_nodes (
                arxiv_id TEXT PRIMARY KEY,
                hop INTEGER NOT NULL,
                expanded_at REAL NOT NULL
            )
            """
        )
        self.conn.commit()

    def upsert_paper(self, record: Dict[str, Any]):
        specter = record.get("specter2_embedding")
        specter_json = json.dumps(specter) if specter is not None else None
        self.conn.execute(
            """
            INSERT INTO papers (
                arxiv_id, s2_paper_id, openalex_id, title, authors,
                published, summary, categories, url, specter2_json, fetched_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(arxiv_id) DO UPDATE SET
                s2_paper_id = COALESCE(excluded.s2_paper_id, papers.s2_paper_id),
                openalex_id = COALESCE(excluded.openalex_id, papers.openalex_id),
                title = excluded.title,
                authors = excluded.authors,
                published = COALESCE(excluded.published, papers.published),
                summary = CASE WHEN length(excluded.summary) > length(COALESCE(papers.summary, '')) THEN excluded.summary ELSE papers.summary END,
                categories = COALESCE(excluded.categories, papers.categories),
                url = COALESCE(excluded.url, papers.url),
                specter2_json = COALESCE(excluded.specter2_json, papers.specter2_json),
                fetched_at = excluded.fetched_at
            """,
            (
                record["arxiv_id"],
                record.get("s2_paper_id"),
                record.get("openalex_id"),
                record["title"],
                record.get("authors", "Unknown"),
                record.get("published", ""),
                record.get("summary", ""),
                record.get("categories", "cs.CL"),
                record.get("url", ""),
                specter_json,
                time.time(),
            ),
        )
        self.conn.commit()

    def upsert_edge(self, edge: Dict[str, Any]):
        intents = edge.get("intents") or []
        contexts = edge.get("contexts") or []
        is_inf = 1 if edge.get("is_influential") else 0
        cit_sent = edge.get("citation_sentence") or (contexts[0] if contexts else "")
        weight = float(edge.get("weight", compute_edge_weight(intents, bool(is_inf))))
        self.conn.execute(
            """
            INSERT INTO edges (
                source_arxiv_id, target_arxiv_id, is_influential,
                intents_json, contexts_json, citation_sentence, weight, source_api
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(source_arxiv_id, target_arxiv_id) DO UPDATE SET
                is_influential = MAX(edges.is_influential, excluded.is_influential),
                intents_json = CASE WHEN length(excluded.intents_json) > length(edges.intents_json) THEN excluded.intents_json ELSE edges.intents_json END,
                contexts_json = CASE WHEN length(excluded.contexts_json) > length(edges.contexts_json) THEN excluded.contexts_json ELSE edges.contexts_json END,
                citation_sentence = CASE WHEN length(excluded.citation_sentence) > length(edges.citation_sentence) THEN excluded.citation_sentence ELSE edges.citation_sentence END,
                weight = MAX(edges.weight, excluded.weight)
            """,
            (
                edge["source_arxiv_id"],
                edge["target_arxiv_id"],
                is_inf,
                json.dumps(intents),
                json.dumps(contexts),
                cit_sent,
                weight,
                edge.get("source_api", "semantic_scholar"),
            ),
        )
        self.conn.commit()

    def mark_expanded(self, arxiv_id: str, hop: int):
        self.conn.execute(
            "INSERT OR REPLACE INTO expanded_nodes (arxiv_id, hop, expanded_at) VALUES (?, ?, ?)",
            (arxiv_id, hop, time.time()),
        )
        self.conn.commit()

    def is_expanded(self, arxiv_id: str) -> bool:
        row = self.conn.execute(
            "SELECT 1 FROM expanded_nodes WHERE arxiv_id = ?", (arxiv_id,)
        ).fetchone()
        return row is not None

    def get_unexpanded_arxiv_ids(self) -> List[str]:
        rows = self.conn.execute(
            """
            SELECT arxiv_id FROM papers
            WHERE arxiv_id NOT IN (SELECT arxiv_id FROM expanded_nodes)
            ORDER BY fetched_at ASC
            """
        ).fetchall()
        return [str(r[0]) for r in rows]

    def clear_expanded(self):
        self.conn.execute("DELETE FROM expanded_nodes")
        self.conn.commit()

    def paper_count(self) -> int:
        return int(self.conn.execute("SELECT COUNT(*) FROM papers").fetchone()[0])

    def edge_count(self) -> int:
        return int(self.conn.execute("SELECT COUNT(*) FROM edges").fetchone()[0])

    def export_dataframes(self) -> Tuple[pd.DataFrame, pd.DataFrame, Optional[np.ndarray]]:
        """Export cached papers and edges into DataFrames + optional SPECTER2 matrix."""
        rows = self.conn.execute(
            """
            SELECT arxiv_id, s2_paper_id, openalex_id, title, authors,
                   published, summary, categories, url, specter2_json
            FROM papers
            ORDER BY published DESC, arxiv_id ASC
            """
        ).fetchall()

        papers_records = []
        specter_vecs = []
        has_all_specter = len(rows) > 0

        for idx, r in enumerate(rows, start=1):
            papers_records.append(
                {
                    "paper_id": idx,
                    "arxiv_id": str(r[0]),
                    "s2_paper_id": r[1],
                    "openalex_id": r[2],
                    "title": r[3],
                    "authors": r[4],
                    "published": r[5],
                    "summary": r[6],
                    "categories": r[7],
                    "url": r[8],
                }
            )
            if r[9]:
                specter_vecs.append(json.loads(r[9]))
            else:
                has_all_specter = False

        papers_df = pd.DataFrame(papers_records)
        if not papers_df.empty:
            papers_df["arxiv_id"] = papers_df["arxiv_id"].astype(str)
        arxiv_to_pid = {rec["arxiv_id"]: rec["paper_id"] for rec in papers_records}

        edge_rows = self.conn.execute(
            """
            SELECT source_arxiv_id, target_arxiv_id, is_influential,
                   intents_json, contexts_json, citation_sentence, weight, source_api
            FROM edges
            """
        ).fetchall()

        edge_records = []
        for er in edge_rows:
            src = arxiv_to_pid.get(er[0])
            tgt = arxiv_to_pid.get(er[1])
            if src and tgt and src != tgt:
                intents = json.loads(er[3] or "[]")
                edge_records.append(
                    {
                        "source": src,
                        "target": tgt,
                        "source_arxiv_id": er[0],
                        "target_arxiv_id": er[1],
                        "is_influential": bool(er[2]),
                        "intents": json.dumps(intents),
                        "primary_intent": primary_intent_from_list(intents),
                        "contexts": er[4] or "[]",
                        "citation_sentence": er[5] or "",
                        "weight": float(er[6]),
                        "source_api": er[7] or "semantic_scholar",
                    }
                )

        edges_df = pd.DataFrame(edge_records)
        specter_matrix = (
            np.asarray(specter_vecs, dtype=np.float32) if has_all_specter and specter_vecs else None
        )
        return papers_df, edges_df, specter_matrix

    def close(self):
        self.conn.close()


class SnowballCrawler:
    """
    2-hop snowball crawler over Semantic Scholar Graph API (with SPECTER2 embeddings)
    and OpenAlex Works API, backed by SQLite caching and exponential backoff.
    """

    def __init__(self, config: Optional[CrawlConfig] = None, session: Optional[requests.Session] = None):
        self.config = config or CrawlConfig()
        self.session = session or requests.Session()
        self.cache = CitationCache(self.config.db_path)

    def _s2_headers(self) -> Dict[str, str]:
        headers = {"User-Agent": "citegraph/0.2"}
        key = self.config.s2_api_key or os.getenv("S2_API_KEY")
        if key:
            headers["x-api-key"] = key
        return headers

    def _request_with_backoff(
        self, url: str, params: Optional[Dict[str, Any]] = None, headers: Optional[Dict[str, str]] = None, max_retries: int = 4
    ) -> Optional[Dict[str, Any]]:
        delay = 1.0
        for attempt in range(max_retries):
            try:
                resp = self.session.get(url, params=params, headers=headers, timeout=20)
                if resp.status_code == 429:
                    retry_after = resp.headers.get("Retry-After")
                    sleep_for = delay
                    if retry_after is not None:
                        try:
                            sleep_for = float(retry_after)
                        except ValueError:
                            sleep_for = delay
                    time.sleep(min(max(0.0, sleep_for), 16.0))
                    delay *= 2
                    continue
                if resp.status_code == 404:
                    return None
                resp.raise_for_status()
                return resp.json()
            except requests.RequestException:
                if attempt == max_retries - 1:
                    return None
                time.sleep(delay)
                delay *= 2
        return None

    @staticmethod
    def _s2_to_record(paper: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if not paper or not paper.get("title"):
            return None
        ext_ids = paper.get("externalIds") or {}
        arxiv_id = ext_ids.get("ArXiv")
        if not arxiv_id:
            return None
        clean_id = strip_arxiv_version(arxiv_id)
        authors = ", ".join(
            a.get("name", "") for a in (paper.get("authors") or [])[:5] if a and a.get("name")
        )
        published = paper.get("publicationDate") or (
            f"{paper['year']}-01-01" if paper.get("year") else ""
        )
        summary = (paper.get("abstract") or "").replace("\n", " ").strip()
        fields = [str(f) for f in (paper.get("fieldsOfStudy") or ["cs.CL"]) if f]
        categories = ", ".join(fields) if fields else "cs.CL"
        emb = (paper.get("embedding") or {}).get("vector")
        return {
            "arxiv_id": clean_id,
            "s2_paper_id": paper.get("paperId"),
            "title": str(paper["title"]).strip(),
            "authors": authors or "Unknown",
            "published": published,
            "summary": summary,
            "categories": categories,
            "url": f"https://arxiv.org/abs/{clean_id}",
            "specter2_embedding": emb,
        }

    def fetch_s2_paper(self, arxiv_id: str) -> Optional[Dict[str, Any]]:
        fields = S2_PAPER_FIELDS + (",embedding.specter_v2" if self.config.fetch_specter2 else "")
        data = self._request_with_backoff(
            f"{S2_BASE}/ARXIV:{strip_arxiv_version(arxiv_id)}",
            params={"fields": fields},
            headers=self._s2_headers(),
        )
        return self._s2_to_record(data) if data else None

    def fetch_openalex_references(self, arxiv_id: str) -> List[Dict[str, Any]]:
        """Fetch referenced works from OpenAlex by arXiv DOI/URL."""
        clean_id = strip_arxiv_version(arxiv_id)
        params: Dict[str, Any] = {
            "filter": f"ids.arxiv:https://arxiv.org/abs/{clean_id}",
            "per-page": 1,
        }
        if self.config.openalex_mailto:
            params["mailto"] = self.config.openalex_mailto
        data = self._request_with_backoff(OPENALEX_BASE, params=params)
        if not data or not data.get("results"):
            return []

        work = data["results"][0]
        ref_ids = (work.get("referenced_works") or [])[:50]
        if not ref_ids:
            return []

        # Batch lookup referenced works via OpenAlex filter
        short_ids = "|".join(rid.rsplit("/", 1)[-1] for rid in ref_ids[:25])
        batch_params: Dict[str, Any] = {"filter": f"openalex_id:{short_ids}", "per-page": 25}
        if self.config.openalex_mailto:
            batch_params["mailto"] = self.config.openalex_mailto
        ref_data = self._request_with_backoff(OPENALEX_BASE, params=batch_params)
        if not ref_data:
            return []

        neighbors = []
        for rw in ref_data.get("results", []):
            if not rw or not rw.get("title"):
                continue
            ids = rw.get("ids") or {}
            oa_arxiv = ids.get("arxiv") or ""
            m = re.search(r"(?:arxiv\.org/abs/|arXiv:)([^\s/]+)", oa_arxiv, re.IGNORECASE)
            if not m:
                continue
            ref_arxiv = strip_arxiv_version(m.group(1))
            authors = ", ".join(
                ((a or {}).get("author") or {}).get("display_name", "")
                for a in (rw.get("authorships") or [])[:5]
                if ((a or {}).get("author") or {}).get("display_name")
            )
            neighbors.append(
                {
                    "arxiv_id": ref_arxiv,
                    "openalex_id": rw.get("id"),
                    "title": str(rw.get("title") or "").strip(),
                    "authors": authors or "Unknown",
                    "published": rw.get("publication_date") or "",
                    "summary": "",
                    "categories": "cs.CL",
                    "url": f"https://arxiv.org/abs/{ref_arxiv}",
                }
            )
        return neighbors

    def _fetch_s2_edges_paginated(self, arxiv_id: str, endpoint: str) -> List[Dict[str, Any]]:
        """Fetch S2 references/citations with limit/offset pagination."""
        items: List[Dict[str, Any]] = []
        offset = 0
        limit = self.config.per_page_limit
        while len(items) < self.config.max_edges_per_node:
            data = self._request_with_backoff(
                f"{S2_BASE}/ARXIV:{arxiv_id}/{endpoint}",
                params={"fields": S2_EDGE_FIELDS, "limit": limit, "offset": offset},
                headers=self._s2_headers(),
            )
            batch = (data or {}).get("data") or []
            if not batch:
                break
            items.extend(batch)
            next_offset = (data or {}).get("next")
            if next_offset is None:
                break
            offset = int(next_offset)
        return items

    def crawl(self) -> Tuple[pd.DataFrame, pd.DataFrame, Optional[np.ndarray]]:
        """Execute a cached 2-hop snowball crawl starting from seed_arxiv_id."""
        seed_id = strip_arxiv_version(self.config.seed_arxiv_id)
        if not self.config.resume:
            self.cache.clear_expanded()

        if not self.cache.is_expanded(seed_id):
            seed_rec = self.fetch_s2_paper(seed_id)
            if seed_rec:
                self.cache.upsert_paper(seed_rec)
            frontier = [seed_id]
        else:
            frontier = self.cache.get_unexpanded_arxiv_ids()

        for hop in range(self.config.hops):
            if not frontier:
                break
            next_frontier: List[str] = []
            for curr_id in frontier:
                if self.cache.paper_count() >= self.config.max_papers:
                    break
                if self.cache.is_expanded(curr_id):
                    continue

                for endpoint, direction in (("references", "ref"), ("citations", "cit")):
                    if self.cache.paper_count() >= self.config.max_papers:
                        break
                    for item in self._fetch_s2_edges_paginated(curr_id, endpoint):
                        neighbor_raw = (
                            item.get("citedPaper") if direction == "ref" else item.get("citingPaper")
                        )
                        rec = self._s2_to_record(neighbor_raw)
                        if not rec:
                            continue
                        nid = rec["arxiv_id"]
                        if self.cache.paper_count() < self.config.max_papers:
                            self.cache.upsert_paper(rec)
                            next_frontier.append(nid)

                        intents = [str(i) for i in (item.get("intents") or []) if i]
                        contexts = [str(c).strip() for c in (item.get("contexts") or []) if c and str(c).strip()]
                        is_inf = bool(item.get("isInfluential", False))
                        src, tgt = (curr_id, nid) if direction == "ref" else (nid, curr_id)
                        if src != tgt:
                            self.cache.upsert_edge(
                                {
                                    "source_arxiv_id": src,
                                    "target_arxiv_id": tgt,
                                    "is_influential": is_inf,
                                    "intents": intents,
                                    "contexts": contexts,
                                    "citation_sentence": contexts[0] if contexts else "",
                                    "weight": compute_edge_weight(intents, is_inf),
                                    "source_api": "semantic_scholar",
                                }
                            )

                if self.config.use_openalex and self.cache.paper_count() < self.config.max_papers:
                    for oa_rec in self.fetch_openalex_references(curr_id):
                        if self.cache.paper_count() < self.config.max_papers:
                            self.cache.upsert_paper(oa_rec)
                        if oa_rec["arxiv_id"] != curr_id:
                            self.cache.upsert_edge(
                                {
                                    "source_arxiv_id": curr_id,
                                    "target_arxiv_id": oa_rec["arxiv_id"],
                                    "is_influential": False,
                                    "intents": ["background"],
                                    "contexts": [],
                                    "citation_sentence": "",
                                    "weight": 1.0,
                                    "source_api": "openalex",
                                }
                            )

                self.cache.mark_expanded(curr_id, hop)
            frontier = list(dict.fromkeys(next_frontier))

        return self.cache.export_dataframes()
