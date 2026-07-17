"""Core reranking engine supporting both LLM reasoning and BGE reranker models."""

import asyncio
import json
import logging
import time
from typing import Any, Dict, List, Optional, Tuple

from app.cache import cache_manager
from app.config import get_settings
from app.metrics import metrics
from app.ollama import ollama_client
from app.prompts import prompt_manager
from app.utils import (
    normalize_auto,
    parse_json_response,
    sanitize_document,
)

logger = logging.getLogger(__name__)

# Known BGE reranker models
BGE_RERANKER_MODELS = [
    "bge-reranker",
    "bge-reranker-base",
    "bge-reranker-large",
    "bge-reranker-v2-m3",
    "qllama/bge-reranker-v2-m3",
    "qllama/bge-reranker-large",
    "hans-tech/bge-reranker-v2-m3",
    "bbjson/bge-reranker-base",
    "xitao/bge-reranker-v2-m3",
]


class RerankingError(Exception):
    """Base exception for reranking errors."""


class ModelNotAvailableError(RerankingError):
    """Raised when the requested model is not available."""


class JSONParsingError(RerankingError):
    """Raised when LLM response cannot be parsed as JSON."""


class Reranker:
    """Document reranker supporting LLM reasoning and BGE reranker models."""

    def __init__(self):
        """Initialize reranker with settings."""
        self.settings = get_settings()
        self.semaphore = asyncio.Semaphore(self.settings.max_concurrency)

    def _is_bge_model(self, model: str) -> bool:
        """Check if the model is a BGE reranker model.

        Args:
            model: Model name to check.

        Returns:
            True if model is a BGE reranker.
        """
        # Check explicit config
        if self.settings.reranker_mode == "bge":
            return True
        if self.settings.reranker_mode == "llm":
            return False

        # Auto-detect based on model name
        model_lower = model.lower()
        return any(bge in model_lower for bge in BGE_RERANKER_MODELS)

    async def _call_ollama(
        self,
        prompt: str,
        system: Optional[str] = None,
        model: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Call Ollama with retry logic.

        Args:
            prompt: The prompt to send.
            system: Optional system prompt.
            model: Optional model override.

        Returns:
            Parsed response dictionary.

        Raises:
            RerankingError: If all retries fail.
        """
        model = model or self.settings.rerank_model
        last_error = None

        for attempt in range(self.settings.max_retries):
            try:
                start_time = time.time()
                response = await ollama_client.generate(
                    model=model,
                    prompt=prompt,
                    system=system,
                    format="json",
                )
                duration = time.time() - start_time

                metrics.record_ollama_request("success", duration)

                # Extract response text
                response_text = response.get("response", "")
                parsed = parse_json_response(response_text)

                if parsed is None:
                    raise JSONParsingError(
                        f"Failed to parse JSON from response: {response_text[:200]}"
                    )

                return parsed

            except JSONParsingError as e:
                last_error = e
                metrics.record_retry("json_parse_error")
                logger.warning(
                    f"JSON parse error on attempt {attempt + 1}: {e}"
                )
            except asyncio.TimeoutError:
                last_error = RerankingError("Request timed out")
                metrics.record_retry("timeout")
                logger.warning(f"Timeout on attempt {attempt + 1}")
            except Exception as e:
                last_error = RerankingError(f"Ollama error: {e}")
                metrics.record_retry("ollama_error")
                logger.warning(f"Ollama error on attempt {attempt + 1}: {e}")

            # Exponential backoff
            if attempt < self.settings.max_retries - 1:
                delay = self.settings.retry_delay * (2**attempt)
                await asyncio.sleep(delay)

        metrics.record_error("max_retries_exceeded")
        raise last_error or RerankingError("Max retries exceeded")

    async def _score_with_bge(
        self,
        query: str,
        documents: List[str],
        model: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Score documents using BGE reranker model via Ollama rerank API.

        Args:
            query: Search query.
            documents: List of documents to score.
            model: Optional model override.

        Returns:
            List of dicts with index and score.
        """
        model = model or self.settings.rerank_model

        start_time = time.time()
        async with self.semaphore:
            # Try native rerank API first (Ollama 0.4+)
            try:
                response = await ollama_client.rerank(
                    model=model,
                    query=query,
                    documents=documents,
                )
                duration = time.time() - start_time
                metrics.record_ollama_request("success", duration)

                # Parse rerank response
                results = response.get("results", [])
                scored = []
                for item in results:
                    idx = item.get("index", 0)
                    # BGE rerankers return relevance_score or score
                    raw_score = item.get(
                        "relevance_score",
                        item.get("score", item.get("distance", 0)),
                    )
                    # Normalize: BGE scores are typically 0-1 or negative
                    if raw_score < 0:
                        score = 0.0
                    elif raw_score > 1:
                        score = normalize_auto(float(raw_score))
                    else:
                        score = float(raw_score)
                    scored.append({"index": idx, "score": score})

                return scored

            except Exception as e:
                logger.warning(
                    f"Native rerank API failed, falling back to embed: {e}"
                )

            # Fallback: use embed API with cosine similarity
            try:
                # Embed query
                query_response = await ollama_client.embed(
                    model=model,
                    input_text=query,
                )
                query_embedding = query_response.get("embeddings", [[]])[0]

                # Embed all documents
                doc_scores = []
                for i, doc in enumerate(documents):
                    doc_response = await ollama_client.embed(
                        model=model,
                        input_text=doc,
                    )
                    doc_embedding = doc_response.get("embeddings", [[]])[0]

                    # Calculate cosine similarity
                    if query_embedding and doc_embedding:
                        score = self._cosine_similarity(
                            query_embedding, doc_embedding
                        )
                    else:
                        score = 0.0

                    doc_scores.append({"index": i, "score": max(0.0, score)})

                duration = time.time() - start_time
                metrics.record_ollama_request("success", duration)
                return doc_scores

            except Exception as e:
                duration = time.time() - start_time
                metrics.record_ollama_request("error", duration)
                raise RerankingError(f"BGE reranking failed: {e}")

    def _cosine_similarity(self, vec_a: List[float], vec_b: List[float]) -> float:
        """Calculate cosine similarity between two vectors.

        Args:
            vec_a: First vector.
            vec_b: Second vector.

        Returns:
            Cosine similarity score.
        """
        import math

        if len(vec_a) != len(vec_b):
            return 0.0

        dot_product = sum(a * b for a, b in zip(vec_a, vec_b))
        norm_a = math.sqrt(sum(a * a for a in vec_a))
        norm_b = math.sqrt(sum(b * b for b in vec_b))

        if norm_a == 0 or norm_b == 0:
            return 0.0

        return dot_product / (norm_a * norm_b)

    async def score_document(
        self,
        query: str,
        document: str,
        model: Optional[str] = None,
        template: Optional[str] = None,
    ) -> float:
        """Score a single document's relevance to a query.

        Args:
            query: Search query.
            document: Document to score.
            model: Optional model override.
            template: Optional template override.

        Returns:
            Normalized relevance score between 0.0 and 1.0.
        """
        template = template or self.settings.prompt_template
        model = model or self.settings.rerank_model
        doc = sanitize_document(document)

        # Check cache
        cached_score = cache_manager.get(query, doc, model, template)
        if cached_score is not None:
            metrics.record_cache_hit()
            return cached_score

        metrics.record_cache_miss()

        # Check if using BGE reranker
        if self._is_bge_model(model):
            start_time = time.time()
            results = await self._score_with_bge(query, [doc], model)
            duration = time.time() - start_time

            if results:
                score = results[0]["score"]
                cache_manager.set(query, doc, model, template, score)
                metrics.record_rerank(model, template, duration, 1)
                metrics.record_score(score)
                return score
            return 0.0

        # LLM-based scoring
        prompt = prompt_manager.get_single_prompt(query, doc, template)
        system = prompt_manager.get_system_prompt(template)

        start_time = time.time()
        async with self.semaphore:
            response = await self._call_ollama(prompt, system, model)
        duration = time.time() - start_time

        raw_score = response.get("score", 0)
        score = normalize_auto(float(raw_score))

        cache_manager.set(query, doc, model, template, score)
        metrics.record_rerank(model, template, duration, 1)
        metrics.record_score(score)

        return score

    async def rerank_documents(
        self,
        query: str,
        documents: List[str],
        top_n: Optional[int] = None,
        model: Optional[str] = None,
        template: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Rerank multiple documents.

        Args:
            query: Search query.
            documents: List of documents to rerank.
            top_n: Number of top results to return.
            model: Optional model override.
            template: Optional template override.

        Returns:
            List of dicts with index, score, and optionally document.
        """
        template = template or self.settings.prompt_template
        model = model or self.settings.rerank_model
        top_n = top_n or self.settings.top_k_default

        if not documents:
            return []

        sanitized_docs = [sanitize_document(doc) for doc in documents]

        # Check cache
        cached_scores: Dict[int, float] = {}
        uncached_indices: List[int] = []

        for i, doc in enumerate(sanitized_docs):
            cached = cache_manager.get(query, doc, model, template)
            if cached is not None:
                cached_scores[i] = cached
                metrics.record_cache_hit()
            else:
                uncached_indices.append(i)
                metrics.record_cache_miss()

        # Score uncached documents
        if uncached_indices:
            uncached_docs = [sanitized_docs[i] for i in uncached_indices]

            if self._is_bge_model(model):
                # Use BGE reranker
                start_time = time.time()
                bge_results = await self._score_with_bge(
                    query, uncached_docs, model
                )
                duration = time.time() - start_time

                for result in bge_results:
                    batch_idx = result["index"]
                    original_idx = uncached_indices[batch_idx]
                    score = result["score"]

                    cached_scores[original_idx] = score
                    cache_manager.set(
                        query,
                        sanitized_docs[original_idx],
                        model,
                        template,
                        score,
                    )
                    metrics.record_score(score)

                metrics.record_rerank(
                    model, template, duration, len(uncached_docs)
                )
            else:
                # Use LLM batch scoring
                prompt = prompt_manager.get_batch_prompt(
                    query, uncached_docs, template
                )
                system = prompt_manager.get_system_prompt(template)

                start_time = time.time()
                async with self.semaphore:
                    response = await self._call_ollama(prompt, system, model)
                duration = time.time() - start_time

                ranking = response.get("ranking", [])

                for rank_item in ranking:
                    batch_idx = rank_item.get("index", 0)
                    raw_score = rank_item.get("score", 0)
                    original_idx = uncached_indices[batch_idx]
                    score = normalize_auto(float(raw_score))

                    cached_scores[original_idx] = score
                    cache_manager.set(
                        query,
                        sanitized_docs[original_idx],
                        model,
                        template,
                        score,
                    )
                    metrics.record_score(score)

                metrics.record_rerank(
                    model, template, duration, len(uncached_docs)
                )

        # Build and sort results
        results = [{"index": idx, "score": score} for idx, score in cached_scores.items()]
        results.sort(key=lambda x: x["score"], reverse=True)

        return results[:top_n]

    async def explain(
        self,
        query: str,
        document: str,
        model: Optional[str] = None,
        template: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Get explanation for document scoring.

        Args:
            query: Search query.
            document: Document to explain.
            model: Optional model override.
            template: Optional template override.

        Returns:
            Dict with score, reasoning, and confidence.
        """
        template = template or self.settings.prompt_template
        model = model or self.settings.rerank_model
        doc = sanitize_document(document)

        # BGE models don't provide explanations
        if self._is_bge_model(model):
            score = await self.score_document(query, doc, model, template)
            return {
                "score": score,
                "reasoning": "Scored using BGE reranker model (no explanation available)",
                "confidence": 0.9,
            }

        prompt = prompt_manager.get_explain_prompt(query, doc, template)
        system = prompt_manager.get_system_prompt(template)

        async with self.semaphore:
            response = await self._call_ollama(prompt, system, model)

        raw_score = response.get("score", 0)
        score = normalize_auto(float(raw_score))
        reasoning = response.get("reasoning", "No reasoning provided")
        confidence = float(response.get("confidence", 0.5))

        return {
            "score": score,
            "reasoning": reasoning,
            "confidence": max(0.0, min(1.0, confidence)),
        }

    async def validate_model(self, model: str) -> bool:
        """Validate that a model is available.

        Args:
            model: Model name to validate.

        Returns:
            True if model is available.
        """
        try:
            models = await ollama_client.list_models()
            available = [m.get("name", "") for m in models]
            return model in available or any(
                model in m for m in available
            )
        except Exception as e:
            logger.error(f"Failed to validate model: {e}")
            return False


# Global reranker instance
reranker = Reranker()
