from unittest.mock import MagicMock

from core.schemas import CrawlConfig
from data.crawler import CitationCache, SnowballCrawler, compute_edge_weight


def test_edge_weight_computation():
    assert compute_edge_weight(["background"], False) == 1.0
    assert compute_edge_weight(["result"], False) == 1.5
    assert compute_edge_weight(["methodology"], False) == 2.0
    assert compute_edge_weight(["methodology"], True) == 3.0


def test_sqlite_cache_and_mocked_snowball_crawl(tmp_path):
    db_path = str(tmp_path / "cache.sqlite")

    # Mock HTTP session for Semantic Scholar & OpenAlex
    session = MagicMock()

    def fake_get(url, params=None, headers=None, timeout=20):
        resp = MagicMock()
        resp.status_code = 200
        resp.headers = {}

        if "semanticscholar.org/graph/v1/paper/ARXIV:1706.03762/references" in url:
            resp.json.return_value = {
                "data": [
                    {
                        "isInfluential": True,
                        "intents": ["methodology"],
                        "contexts": ["We replace recurrence with attention from Bahdanau et al."],
                        "citedPaper": {
                            "paperId": "s2_bahdanau",
                            "externalIds": {"ArXiv": "1409.0473"},
                            "title": "Neural Machine Translation by Jointly Learning to Align and Translate",
                            "authors": [{"name": "Dzmitry Bahdanau"}],
                            "publicationDate": "2014-09-01",
                            "abstract": "Attention alignment mechanism.",
                            "fieldsOfStudy": ["Computer Science"],
                        },
                    }
                ]
            }
        elif "semanticscholar.org/graph/v1/paper/ARXIV:1706.03762/citations" in url:
            resp.json.return_value = {
                "data": [
                    {
                        "isInfluential": True,
                        "intents": ["methodology"],
                        "contexts": ["BERT builds on the Transformer encoder."],
                        "citingPaper": {
                            "paperId": "s2_bert",
                            "externalIds": {"ArXiv": "1810.04805"},
                            "title": "BERT",
                            "authors": [{"name": "Jacob Devlin"}],
                            "publicationDate": "2018-10-11",
                            "abstract": "Bidirectional Transformer.",
                            "fieldsOfStudy": ["Computer Science"],
                        },
                    }
                ]
            }
        elif "semanticscholar.org/graph/v1/paper/ARXIV:1706.03762" in url:
            resp.json.return_value = {
                "paperId": "s2_transformer",
                "externalIds": {"ArXiv": "1706.03762"},
                "title": "Attention Is All You Need",
                "authors": [{"name": "Ashish Vaswani"}],
                "publicationDate": "2017-06-12",
                "abstract": "We propose the Transformer.",
                "fieldsOfStudy": ["Computer Science"],
                "embedding": {"vector": [0.1, 0.2, 0.3, 0.4]},
            }
        elif "api.openalex.org/works" in url and "ids.arxiv" in (params or {}).get("filter", ""):
            resp.json.return_value = {
                "results": [{"referenced_works": ["https://openalex.org/W999"]}]
            }
        elif "api.openalex.org/works" in url:
            resp.json.return_value = {
                "results": [
                    {
                        "id": "https://openalex.org/W999",
                        "ids": {"arxiv": "https://arxiv.org/abs/1409.0473"},
                        "title": "Neural Machine Translation by Jointly Learning to Align and Translate",
                        "authorships": [{"author": {"display_name": "Dzmitry Bahdanau"}}],
                        "publication_date": "2014-09-01",
                    }
                ]
            }
        else:
            resp.json.return_value = {"data": []}
        return resp

    session.get.side_effect = fake_get

    cfg = CrawlConfig(
        seed_arxiv_id="1706.03762",
        hops=1,
        max_papers=20,
        fetch_specter2=True,
        use_openalex=True,
        db_path=db_path,
    )
    crawler = SnowballCrawler(config=cfg, session=session)
    papers_df, edges_df, _ = crawler.crawl()

    assert len(papers_df) == 3
    assert len(edges_df) == 2
    assert set(edges_df["primary_intent"]) == {"methodology"}
    assert edges_df["is_influential"].all()
    assert (edges_df["weight"] == 3.0).all()

    # Verify SQLite persistence on reopen
    cache2 = CitationCache(db_path)
    assert cache2.paper_count() == 3
    assert cache2.edge_count() == 2
    assert cache2.is_expanded("1706.03762")
    p2, e2, _ = cache2.export_dataframes()
    assert len(p2) == 3 and len(e2) == 2
    cache2.close()


def test_crawler_pagination_429_nulls_api_key_and_resume(tmp_path, monkeypatch):
    monkeypatch.setattr("time.sleep", lambda _s: None)
    db_path = str(tmp_path / "hardened.sqlite")
    seen_headers = []
    seen_offsets = []
    rate_limit_hits = {"count": 0}

    session = MagicMock()

    def fake_get(url, params=None, headers=None, timeout=20):
        seen_headers.append(headers or {})
        resp = MagicMock()
        resp.headers = {}
        resp.status_code = 200

        if "/references" in url:
            offset = (params or {}).get("offset", 0)
            seen_offsets.append(offset)
            if offset == 0 and rate_limit_hits["count"] == 0:
                rate_limit_hits["count"] += 1
                resp.status_code = 429
                resp.headers = {"Retry-After": "1.5"}
                return resp

            if offset == 0:
                resp.json.return_value = {
                    "next": 1,
                    "data": [
                        # Duplicate + null contexts/intents/authors
                        {
                            "isInfluential": None,
                            "intents": None,
                            "contexts": [None, ""],
                            "citedPaper": {
                                "paperId": "s2_p1",
                                "externalIds": {"ArXiv": "1409.0473v2"},
                                "title": "Paper A",
                                "authors": [None, {"name": "Alice"}],
                                "year": 2014,
                                "abstract": None,
                                "fieldsOfStudy": None,
                            },
                        },
                        # Missing ArXiv ID -> skipped safely
                        {"citedPaper": {"title": "No ArXiv"}},
                    ],
                }
            else:
                resp.json.return_value = {
                    "next": None,
                    "data": [
                        {
                            "isInfluential": False,
                            "intents": ["background"],
                            "contexts": ["Second page citation."],
                            "citedPaper": {
                                "paperId": "s2_p2",
                                "externalIds": {"ArXiv": "1810.04805"},
                                "title": "Paper B",
                                "authors": [{"name": "Bob"}],
                                "publicationDate": "2018-10-11",
                                "abstract": "Page 2 abstract.",
                                "fieldsOfStudy": ["cs.CL"],
                            },
                        }
                    ],
                }
        elif "/citations" in url:
            resp.json.return_value = {"data": []}
        elif "semanticscholar.org/graph/v1/paper/ARXIV:1706.03762" in url:
            resp.json.return_value = {
                "paperId": "s2_seed",
                "externalIds": {"ArXiv": "1706.03762"},
                "title": "Seed Paper",
                "authors": [{"name": "Vaswani"}],
                "publicationDate": "2017-06-12",
                "abstract": "Seed abstract.",
            }
        elif "api.openalex.org/works" in url and "ids.arxiv" in (params or {}).get("filter", ""):
            resp.json.return_value = {"results": [{"referenced_works": ["https://openalex.org/W1"]}]}
        elif "api.openalex.org/works" in url:
            resp.json.return_value = {
                "results": [
                    {
                        "id": "https://openalex.org/W1",
                        "ids": {"arxiv": "https://arxiv.org/abs/1409.0473v1"},
                        "title": "Paper A",
                        "authorships": [None, {"author": {"display_name": "Alice"}}],
                        "publication_date": "2014-09-01",
                    }
                ]
            }
        else:
            resp.json.return_value = {"data": []}
        return resp

    session.get.side_effect = fake_get

    # Hop 1 crawl with S2 API key & pagination & 429 retry
    cfg = CrawlConfig(
        seed_arxiv_id="1706.03762",
        hops=1,
        max_papers=50,
        per_page_limit=1,
        fetch_specter2=False,
        use_openalex=True,
        resume=True,
        db_path=db_path,
        s2_api_key="test-key-123",
    )
    crawler = SnowballCrawler(config=cfg, session=session)
    papers_df, edges_df, _ = crawler.crawl()

    assert any(h.get("x-api-key") == "test-key-123" for h in seen_headers)
    assert 0 in seen_offsets and 1 in seen_offsets
    assert rate_limit_hits["count"] == 1
    # 1706.03762, 1409.0473 (deduped across S2 + OpenAlex), 1810.04805
    assert set(papers_df["arxiv_id"]) == {"1706.03762", "1409.0473", "1810.04805"}
    assert len(edges_df) == 2

    # Resume after interruption: seed is expanded, 1409.0473 & 1810.04805 are unexpanded
    unexpanded = crawler.cache.get_unexpanded_arxiv_ids()
    assert set(unexpanded) == {"1409.0473", "1810.04805"}
    crawler.crawl()
    assert crawler.cache.get_unexpanded_arxiv_ids() == []

