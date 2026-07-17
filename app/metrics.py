"""Metrics module for Prometheus-compatible monitoring."""

import time
from collections import defaultdict
from typing import Dict, Optional

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)


class MetricsCollector:
    """Collects and exposes metrics for Prometheus scraping."""

    def __init__(self):
        """Initialize metrics collectors."""
        # Request metrics
        self.requests_total = Counter(
            "reranker_requests_total",
            "Total number of reranking requests",
            ["method", "endpoint", "status"],
        )

        self.request_duration = Histogram(
            "reranker_request_duration_seconds",
            "Request duration in seconds",
            ["method", "endpoint"],
            buckets=[0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0],
        )

        # Reranking metrics
        self.rerank_duration = Histogram(
            "reranker_rerank_duration_seconds",
            "Reranking operation duration",
            ["model", "template"],
            buckets=[0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0],
        )

        self.rerank_documents = Histogram(
            "reranker_rerank_documents_count",
            "Number of documents in rerank request",
            buckets=[1, 2, 5, 10, 20, 50, 100],
        )

        # Ollama metrics
        self.ollama_requests_total = Counter(
            "reranker_ollama_requests_total",
            "Total Ollama API requests",
            ["status"],
        )

        self.ollama_duration = Histogram(
            "reranker_ollama_duration_seconds",
            "Ollama API request duration",
            buckets=[0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0],
        )

        # Cache metrics
        self.cache_hits = Counter(
            "reranker_cache_hits_total",
            "Total cache hits",
        )

        self.cache_misses = Counter(
            "reranker_cache_misses_total",
            "Total cache misses",
        )

        # Error metrics
        self.errors_total = Counter(
            "reranker_errors_total",
            "Total errors",
            ["type"],
        )

        self.retries_total = Counter(
            "reranker_retries_total",
            "Total retry attempts",
            ["reason"],
        )

        # Concurrency
        self.active_requests = Gauge(
            "reranker_active_requests",
            "Number of active requests being processed",
        )

        # Health
        self.ollama_healthy = Gauge(
            "reranker_ollama_healthy",
            "Ollama health status (1=healthy, 0=unhealthy)",
        )

        # Score distribution
        self.score_distribution = Histogram(
            "reranker_score_distribution",
            "Distribution of reranking scores",
            buckets=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
        )

        # Internal tracking
        self._start_time = time.time()

    def record_request(
        self, method: str, endpoint: str, status: str, duration: float
    ):
        """Record an API request."""
        self.requests_total.labels(
            method=method, endpoint=endpoint, status=status
        ).inc()
        self.request_duration.labels(method=method, endpoint=endpoint).observe(
            duration
        )

    def record_rerank(
        self,
        model: str,
        template: str,
        duration: float,
        doc_count: int,
    ):
        """Record a reranking operation."""
        self.rerank_duration.labels(model=model, template=template).observe(
            duration
        )
        self.rerank_documents.observe(doc_count)

    def record_ollama_request(self, status: str, duration: float):
        """Record an Ollama API request."""
        self.ollama_requests_total.labels(status=status).inc()
        self.ollama_duration.observe(duration)

    def record_cache_hit(self):
        """Record a cache hit."""
        self.cache_hits.inc()

    def record_cache_miss(self):
        """Record a cache miss."""
        self.cache_misses.inc()

    def record_error(self, error_type: str):
        """Record an error."""
        self.errors_total.labels(type=error_type).inc()

    def record_retry(self, reason: str):
        """Record a retry attempt."""
        self.retries_total.labels(reason=reason).inc()

    def set_active_requests(self, count: int):
        """Set the number of active requests."""
        self.active_requests.set(count)

    def set_ollama_healthy(self, healthy: bool):
        """Set Ollama health status."""
        self.ollama_healthy.set(1 if healthy else 0)

    def record_score(self, score: float):
        """Record a reranking score."""
        self.score_distribution.observe(score)

    def get_metrics(self) -> bytes:
        """Get Prometheus metrics in exposition format."""
        return generate_latest()

    def get_content_type(self) -> str:
        """Get the content type for metrics endpoint."""
        return CONTENT_TYPE_LATEST

    def get_stats(self) -> dict:
        """Get summary statistics."""
        uptime = time.time() - self._start_time
        return {
            "uptime_seconds": round(uptime, 2),
            "requests_total": self.requests_total._value.get(),
            "errors_total": self.errors_total._value.get(),
            "cache_hits": self.cache_hits._value.get(),
            "cache_misses": self.cache_misses._value.get(),
        }


# Global metrics collector instance
metrics = MetricsCollector()
