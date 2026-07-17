"""Ollama client module for interacting with the Ollama REST API."""

import json
import logging
from typing import Any, Dict, List, Optional

import httpx

from app.config import get_settings

logger = logging.getLogger(__name__)


class OllamaClient:
    """Async client for Ollama API interactions."""

    def __init__(self):
        """Initialize the Ollama client with settings."""
        self.settings = get_settings()
        self.base_url = self.settings.ollama_base_url
        self.timeout = self.settings.request_timeout
        self._client: Optional[httpx.AsyncClient] = None

    async def _get_client(self) -> httpx.AsyncClient:
        """Get or create the HTTP client with connection pooling."""
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                base_url=self.base_url,
                timeout=httpx.Timeout(self.timeout),
                limits=httpx.Limits(
                    max_connections=50,
                    max_keepalive_connections=10,
                    keepalive_expiry=30,
                ),
            )
        return self._client

    async def close(self):
        """Close the HTTP client."""
        if self._client and not self._client.is_closed:
            await self._client.aclose()

    async def health_check(self) -> bool:
        """Check if Ollama is available."""
        try:
            client = await self._get_client()
            response = await client.get("/api/tags")
            return response.status_code == 200
        except Exception as e:
            logger.error(f"Ollama health check failed: {e}")
            return False

    async def list_models(self) -> List[Dict[str, Any]]:
        """List all available models in Ollama."""
        try:
            client = await self._get_client()
            response = await client.get("/api/tags")
            response.raise_for_status()
            data = response.json()
            return data.get("models", [])
        except Exception as e:
            logger.error(f"Failed to list models: {e}")
            return []

    async def generate(
        self,
        model: str,
        prompt: str,
        system: Optional[str] = None,
        format: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Generate a response from Ollama.

        Args:
            model: The model name to use.
            prompt: The prompt to send.
            system: Optional system prompt.
            format: Optional response format (e.g., "json").

        Returns:
            Dictionary containing the response.
        """
        client = await self._get_client()

        payload: Dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "stream": False,
        }

        if system:
            payload["system"] = system

        if format:
            payload["format"] = format

        try:
            response = await client.post("/api/generate", json=payload)
            response.raise_for_status()
            return response.json()
        except httpx.TimeoutException:
            logger.error(f"Ollama request timed out for model {model}")
            raise
        except httpx.HTTPStatusError as e:
            logger.error(f"Ollama HTTP error: {e.response.status_code}")
            raise
        except Exception as e:
            logger.error(f"Ollama request failed: {e}")
            raise

    async def chat(
        self,
        model: str,
        messages: List[Dict[str, str]],
        format: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Use chat API for multi-turn conversations.

        Args:
            model: The model name to use.
            messages: List of message dicts with role and content.
            format: Optional response format.

        Returns:
            Dictionary containing the response.
        """
        client = await self._get_client()

        payload: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": False,
        }

        if format:
            payload["format"] = format

        try:
            response = await client.post("/api/chat", json=payload)
            response.raise_for_status()
            return response.json()
        except Exception as e:
            logger.error(f"Ollama chat request failed: {e}")
            raise

    async def embed(
        self,
        model: str,
        input_text: str,
    ) -> Dict[str, Any]:
        """Get embeddings from Ollama (for BGE reranker models).

        Args:
            model: The model name to use.
            input_text: The text to embed.

        Returns:
            Dictionary containing embeddings.
        """
        client = await self._get_client()

        payload: Dict[str, Any] = {
            "model": model,
            "input": input_text,
        }

        try:
            response = await client.post("/api/embed", json=payload)
            response.raise_for_status()
            return response.json()
        except httpx.TimeoutException:
            logger.error(f"Ollama embed request timed out for model {model}")
            raise
        except httpx.HTTPStatusError as e:
            logger.error(f"Ollama embed HTTP error: {e.response.status_code}")
            raise
        except Exception as e:
            logger.error(f"Ollama embed request failed: {e}")
            raise

    async def rerank(
        self,
        model: str,
        query: str,
        documents: List[str],
    ) -> Dict[str, Any]:
        """Use Ollama's reranking API (for reranker models).

        Args:
            model: The reranker model name.
            query: The query text.
            documents: List of documents to rerank.

        Returns:
            Dictionary containing reranking results with scores.
        """
        client = await self._get_client()

        payload: Dict[str, Any] = {
            "model": model,
            "query": query,
            "documents": documents,
        }

        try:
            response = await client.post("/api/rerank", json=payload)
            response.raise_for_status()
            return response.json()
        except httpx.TimeoutException:
            logger.error(f"Ollama rerank request timed out for model {model}")
            raise
        except httpx.HTTPStatusError as e:
            logger.error(f"Ollama rerank HTTP error: {e.response.status_code}")
            raise
        except Exception as e:
            logger.error(f"Ollama rerank request failed: {e}")
            raise


# Global client instance
ollama_client = OllamaClient()
