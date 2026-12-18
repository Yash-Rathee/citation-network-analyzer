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
