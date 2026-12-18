from pathlib import Path

from fastapi.testclient import TestClient

from api.server import create_app
from cli import main as cli_main
from mcp_server.server import build_mcp_server, reading_path, trace_lineage

PREBUILT = Path(__file__).resolve().parent.parent / "data" / "prebuilt"


def test_fastapi_endpoints_on_prebuilt():
    app = create_app(
        papers_csv=str(PREBUILT / "papers.csv"),
        edges_csv=str(PREBUILT / "citation_edges.csv"),
        graphml_path=str(PREBUILT / "citation_network.graphml"),
        faiss_index_path=str(PREBUILT / "faiss.index"),
        citations_csv=str(PREBUILT / "all_citations.csv"),
    )
    client = TestClient(app)

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_metrics = client.get("/metrics")
    assert r_metrics.status_code == 200
    assert r_metrics.json()["stats"]["num_nodes"] == 16
    assert r_metrics.json()["contrasting_edges_count"] >= 1

    r_comm = client.get("/communities")
    assert r_comm.status_code == 200
    assert r_comm.json()["num_communities"] >= 1

    r_lin = client.get("/lineage/2?depth=2")
    assert r_lin.status_code == 200
    assert r_lin.json()["paper"]["title"] == "Attention Is All You Need"

    r_path = client.get("/reading-path?k=6")
    assert r_path.status_code == 200
    assert r_path.json()["count"] == 6


def test_mcp_tools_and_cli(tmp_path):
    lin = trace_lineage(
        paper_id=6,
        depth=2,
        papers_csv=str(PREBUILT / "papers.csv"),
        edges_csv=str(PREBUILT / "citation_edges.csv"),
        graphml_path=str(PREBUILT / "citation_network.graphml"),
        citations_csv=str(PREBUILT / "all_citations.csv"),
    )
    assert lin["status"] == "success"
    assert lin["verification"]["verified"] is True

    path = reading_path(
        topic=None,
        k=5,
        papers_csv=str(PREBUILT / "papers.csv"),
        edges_csv=str(PREBUILT / "citation_edges.csv"),
        graphml_path=str(PREBUILT / "citation_network.graphml"),
    )
    assert len(path) == 5

    mcp = build_mcp_server()
    assert mcp.name == "citegraph"

    # CLI eval on prebuilt directory
    assert cli_main(["eval", "--data-dir", str(PREBUILT)]) == 0
