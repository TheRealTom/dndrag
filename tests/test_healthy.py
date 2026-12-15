from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from dndrag.api.main import app
from dndrag.config import get_settings

# Setup TestClient for requests
client = TestClient(app)


@pytest.fixture(autouse=True)
def mock_env(monkeypatch):
    # --- BEFORE EACH TEST (Setup) ---
    monkeypatch.setenv("GEMINI_API_KEY", "test-dummy-key")
    get_settings.cache_clear()

    yield  # Pytest pauses here and runs the actual test function

    # --- AFTER EACH TEST (Teardown) ---
    get_settings.cache_clear()


def test_health_ok():
    """Mock the HTTPClient response and test succesful response"""
    with patch("dndrag.api.main.HttpClient") as mock_http_client:
        mock_http_client.return_value.heartbeat.return_value = 123456789

        response = client.get("/health")

        assert response.status_code == 200
        assert response.json() == {"status": "ok", "chroma_heartbeat": 123456789}


def test_health_chroma_unavailable():
    """Mock the HTTPClient response and test ChromaDB error"""
    with patch("dndrag.api.main.HttpClient") as mock_http_client:
        mock_http_client.side_effect = ConnectionError("Chroma down")

        response = client.get("/health")

        assert response.status_code == 503
        assert (
            response.json()["detail"] == "ChromaDB unreachable for Dwarfs: Chroma down"
        )
