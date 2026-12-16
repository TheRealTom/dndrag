from fastapi.testclient import TestClient

from dndrag.api.main import app


class StubHealthyChroma:
    def heartbeat(self) -> int:
        return 1734381720000000000


class StubBrokenChroma:
    def heartbeat(self) -> int:
        raise ConnectionError("Connection refused")


def test_health_ok(monkeypatch):
    """Mock the HTTPClient response and test succesful response"""
    monkeypatch.setattr(
        "dndrag.api.main.get_chroma_httpclient", lambda: StubHealthyChroma()
    )
    client = TestClient(app)

    response = client.get("/health")

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert isinstance(data["chroma_heartbeat"], int)


def test_health_check_chroma_unreachable_returns_503(monkeypatch) -> None:
    monkeypatch.setattr(
        "dndrag.api.main.get_chroma_httpclient", lambda: StubBrokenChroma()
    )
    client = TestClient(app)

    response = client.get("/health")

    assert response.status_code == 503
    assert "ChromaDB unreachable" in response.json()["detail"]
