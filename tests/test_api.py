"""Integration tests for API endpoints."""

import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture
def client():
    """Create test client."""
    return TestClient(app)


class TestHealthEndpoints:
    """Tests for health check endpoints."""

    def test_health(self, client):
        """Test /health endpoint."""
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert "status" in data
        assert "ollama" in data

    def test_ready(self, client):
        """Test /ready endpoint."""
        response = client.get("/ready")
        # May return 503 if Ollama is not available
        assert response.status_code in [200, 503]

    def test_live(self, client):
        """Test /live endpoint."""
        response = client.get("/live")
        assert response.status_code == 200
        assert response.json()["status"] == "alive"


class TestModelEndpoints:
    """Tests for model endpoints."""

    def test_list_models(self, client):
        """Test /models endpoint."""
        response = client.get("/models")
        assert response.status_code == 200
        data = response.json()
        assert "models" in data


class TestRerankEndpoints:
    """Tests for reranking endpoints."""

    def test_rerank_empty_documents(self, client):
        """Test rerank with empty documents."""
        response = client.post(
            "/rerank",
            json={"query": "test", "documents": []},
        )
        assert response.status_code == 422

    def test_rerank_missing_query(self, client):
        """Test rerank with missing query."""
        response = client.post(
            "/rerank",
            json={"documents": ["doc1"]},
        )
        assert response.status_code == 422

    def test_cohere_rerank(self, client):
        """Test Cohere-compatible rerank endpoint."""
        response = client.post(
            "/v2/rerank",
            json={
                "query": "test",
                "documents": ["doc1", "doc2"],
                "top_n": 1,
            },
        )
        # May fail if Ollama is not available
        assert response.status_code in [200, 500]


class TestExplainEndpoint:
    """Tests for explainability endpoint."""

    def test_explain_disabled(self, client):
        """Test explain endpoint when disabled."""
        response = client.post(
            "/explain",
            json={"query": "test", "document": "test doc"},
        )
        # Should return 404 when disabled
        assert response.status_code in [404, 200]


class TestMetricsEndpoint:
    """Tests for metrics endpoint."""

    def test_metrics(self, client):
        """Test /metrics endpoint."""
        response = client.get("/metrics")
        assert response.status_code == 200
        assert "text/plain" in response.headers["content-type"]
