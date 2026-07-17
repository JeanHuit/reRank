"""Tests for the reranking engine."""

import pytest
import asyncio
from unittest.mock import AsyncMock, patch, MagicMock

from app.reranker import Reranker, normalize_auto
from app.prompts import prompt_manager


class TestPromptManager:
    """Tests for prompt manager."""

    def test_get_system_prompt(self):
        """Test getting system prompt."""
        prompt = prompt_manager.get_system_prompt("default")
        assert "JSON" in prompt

    def test_get_single_prompt(self):
        """Test getting single document prompt."""
        prompt = prompt_manager.get_single_prompt("query", "document")
        assert "query" in prompt
        assert "document" in prompt

    def test_get_batch_prompt(self):
        """Test getting batch prompt."""
        docs = ["doc1", "doc2", "doc3"]
        prompt = prompt_manager.get_batch_prompt("query", docs)
        assert "query" in prompt
        assert "[0]" in prompt
        assert "[1]" in prompt

    def test_list_templates(self):
        """Test listing available templates."""
        templates = prompt_manager.list_templates()
        assert "default" in templates
        assert "legal" in templates
        assert "code" in templates


class TestReranker:
    """Tests for the reranking engine."""

    def test_init(self):
        """Test reranker initialization."""
        reranker = Reranker()
        assert reranker.settings is not None

    @pytest.mark.asyncio
    async def test_score_document_mock(self):
        """Test scoring with mocked Ollama."""
        reranker = Reranker()

        with patch("app.reranker.ollama_client") as mock_client:
            mock_client.generate = AsyncMock(
                return_value={"response": '{"score": 85}'}
            )

            with patch("app.reranker.cache_manager") as mock_cache:
                mock_cache.get.return_value = None

                score = await reranker.score_document(
                    "test query",
                    "test document",
                )

                assert 0.0 <= score <= 1.0
