from pathlib import Path

import networkx as nx
import pandas as pd
from fastapi.testclient import TestClient

from api.server import create_app
from cli import main as cli_main
from core.analytics import compute_field_growth, detect_emerging_clusters

PREBUILT = Path(__file__).resolve().parent.parent / "data" / "prebuilt"


def test_field_growth_and_emerging_clusters():
    papers_df = pd.DataFrame([
        {"paper_id": 1, "published": "2020-01-01"},
        {"paper_id": 2, "published": "2020-06-01"},
        {"paper_id": 3, "published": "2021-01-01"},
        {"paper_id": 4, "published": "2023-05-01"},
        {"paper_id": 5, "published": "2024-02-01"},
        {"paper_id": 6, "published": "2024-08-01"},
    ])
    growth = compute_field_growth(papers_df)
    assert [g["year"] for g in growth] == [2020, 2021, 2023, 2024]
    assert growth[-1]["cumulative"] == 6

    # Community 1 appears only in 2023-2024 => positive share growth and highest burst
    comm_map = {1: 0, 2: 0, 3: 0, 4: 1, 5: 1, 6: 1}
    emerging = detect_emerging_clusters(papers_df, comm_map, recent_years=2)
    assert emerging[0]["community_id"] == 1
    assert emerging[0]["share_growth"] > 0
    assert emerging[0]["burst_score"] > emerging[1]["burst_score"]

    G = nx.DiGraph()
    G.add_nodes_from(range(1, 7))
    assert G.number_of_nodes() == 6


def test_temporal_api_and_cli():
    app = create_app(
        papers_csv=str(PREBUILT / "papers.csv"),
        edges_csv=str(PREBUILT / "citation_edges.csv"),
        graphml_path=str(PREBUILT / "citation_network.graphml"),
        faiss_index_path=str(PREBUILT / "faiss.index"),
        citations_csv=str(PREBUILT / "all_citations.csv"),
    )
    client = TestClient(app)
    resp = client.get("/temporal?recent_years=2")
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["field_growth"]) > 0
    assert len(body["emerging_clusters"]) > 0

    assert cli_main(["temporal", "--data-dir", str(PREBUILT), "--recent-years", "2"]) == 0
