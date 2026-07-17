"""Tests for the LLM Reranking Service."""

import pytest
from app.config import Settings
from app.models import RerankRequest, CohereRerankRequest
from app.utils import (
    parse_json_response,
    normalize_auto,
    generate_request_id,
    sanitize_document,
)


class TestConfig:
    """Tests for configuration module."""

    def test_default_settings(self):
        """Test default settings values."""
        settings = Settings()
        assert settings.host == "0.0.0.0"
        assert settings.port == 8000
        assert settings.rerank_model == "qwen3"
        assert settings.cache_enabled is True
        assert settings.max_concurrency == 10

    def test_settings_from_env(self, monkeypatch):
        """Test settings from environment variables."""
        monkeypatch.setenv("PORT", "9000")
        monkeypatch.setenv("RERANK_MODEL", "llama3")
        settings = Settings()
        assert settings.port == 9000
        assert settings.rerank_model == "llama3"


class TestUtils:
    """Tests for utility functions."""

    def test_parse_json_valid(self):
        """Test parsing valid JSON."""
        result = parse_json_response('{"score": 85}')
        assert result == {"score": 85}

    def test_parse_json_markdown(self):
        """Test parsing JSON from markdown code block."""
        response = '```json\n{"score": 85}\n```'
        result = parse_json_response(response)
        assert result == {"score": 85}

    def test_parse_json_invalid(self):
        """Test parsing invalid JSON."""
        result = parse_json_response("not json")
        assert result is None

    def test_normalize_auto_100(self):
        """Test auto-normalization for 0-100 scale."""
        assert normalize_auto(50) == 0.5
        assert normalize_auto(100) == 1.0
        assert normalize_auto(0) == 0.0

    def test_normalize_auto_10(self):
        """Test auto-normalization for 0-10 scale."""
        assert normalize_auto(5) == 0.5
        assert normalize_auto(10) == 1.0

    def test_generate_request_id(self):
        """Test request ID generation."""
        rid = generate_request_id()
        assert rid.startswith("req_")
        assert len(rid) == 16  # req_ + 12 hex chars

    def test_sanitize_document(self):
        """Test document sanitization."""
        doc = "  Hello   World  \n\n  Test  "
        result = sanitize_document(doc)
        assert result == "Hello World Test"

    def test_sanitize_empty(self):
        """Test sanitizing empty document."""
        assert sanitize_document("") == ""
        assert sanitize_document(None) == ""


class TestModels:
    """Tests for Pydantic models."""

    def test_rerank_request(self):
        """Test RerankRequest model."""
        request = RerankRequest(
            query="test query",
            documents=["doc1", "doc2"],
            top_n=2,
        )
        assert request.query == "test query"
        assert len(request.documents) == 2
        assert request.top_n == 2

    def test_rerank_request_validation(self):
        """Test RerankRequest validation."""
        with pytest.raises(Exception):
            RerankRequest(query="", documents=["doc1"])

    def test_cohere_request(self):
        """Test CohereRerankRequest model."""
        request = CohereRerankRequest(
            query="test query",
            documents=["doc1", "doc2"],
            return_documents=True,
        )
        assert request.return_documents is True


class TestCache:
    """Tests for caching module."""

    def test_lru_cache_set_get(self):
        """Test LRU cache set and get."""
        from app.cache import LRUCache

        cache = LRUCache(max_size=100, ttl=3600)
        cache.set("key1", "value1")
        assert cache.get("key1") == "value1"

    def test_lru_cache_miss(self):
        """Test LRU cache miss."""
        from app.cache import LRUCache

        cache = LRUCache(max_size=100, ttl=3600)
        assert cache.get("nonexistent") is None

    def test_lru_cache_stats(self):
        """Test LRU cache statistics."""
        from app.cache import LRUCache

        cache = LRUCache(max_size=100, ttl=3600)
        cache.set("key1", "value1")
        cache.get("key1")
        cache.get("nonexistent")

        stats = cache.stats()
        assert stats["hits"] == 1
        assert stats["misses"] == 1
        assert stats["size"] == 1
