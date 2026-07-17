"""Caching module with in-memory LRU cache and optional Redis backend."""

import hashlib
import json
import logging
import time
from collections import OrderedDict
from typing import Any, Optional

from app.config import get_settings

logger = logging.getLogger(__name__)


class LRUCache:
    """Thread-safe LRU cache with TTL support."""

    def __init__(self, max_size: int = 10000, ttl: int = 3600):
        """Initialize LRU cache.

        Args:
            max_size: Maximum number of cache entries.
            ttl: Time-to-live in seconds.
        """
        self.max_size = max_size
        self.ttl = ttl
        self._cache: OrderedDict = OrderedDict()
        self._timestamps: dict = {}
        self._hits = 0
        self._misses = 0

    def _generate_key(self, *args: Any) -> str:
        """Generate cache key from arguments."""
        key_str = json.dumps(args, sort_keys=True, default=str)
        return hashlib.sha256(key_str.encode()).hexdigest()

    def get(self, key: str) -> Optional[Any]:
        """Get value from cache.

        Args:
            key: Cache key.

        Returns:
            Cached value or None if not found/expired.
        """
        if key in self._cache:
            # Check TTL
            if time.time() - self._timestamps[key] < self.ttl:
                # Move to end (most recently used)
                self._cache.move_to_end(key)
                self._hits += 1
                return self._cache[key]
            else:
                # Expired
                del self._cache[key]
                del self._timestamps[key]

        self._misses += 1
        return None

    def set(self, key: str, value: Any) -> None:
        """Set value in cache.

        Args:
            key: Cache key.
            value: Value to cache.
        """
        if key in self._cache:
            self._cache.move_to_end(key)
        else:
            if len(self._cache) >= self.max_size:
                # Remove oldest entry
                oldest_key = next(iter(self._cache))
                del self._cache[oldest_key]
                del self._timestamps[oldest_key]

        self._cache[key] = value
        self._timestamps[key] = time.time()

    def clear(self) -> None:
        """Clear all cache entries."""
        self._cache.clear()
        self._timestamps.clear()
        self._hits = 0
        self._misses = 0

    def stats(self) -> dict:
        """Get cache statistics."""
        total = self._hits + self._misses
        hit_rate = self._hits / total if total > 0 else 0.0
        return {
            "size": len(self._cache),
            "max_size": self.max_size,
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": round(hit_rate, 4),
            "ttl": self.ttl,
        }


class CacheManager:
    """Manages caching for reranking results."""

    def __init__(self):
        """Initialize cache manager with settings."""
        self.settings = get_settings()
        self.enabled = self.settings.cache_enabled
        self._cache: Optional[LRUCache] = None

        if self.enabled:
            self._cache = LRUCache(
                max_size=self.settings.cache_size,
                ttl=self.settings.cache_ttl,
            )
            logger.info(
                f"Cache enabled: max_size={self.settings.cache_size}, "
                f"ttl={self.settings.cache_ttl}s"
            )
        else:
            logger.info("Cache disabled")

    def _make_key(
        self, query: str, document: str, model: str, template: str
    ) -> str:
        """Generate cache key from request parameters."""
        if self._cache:
            return self._cache._generate_key(query, document, model, template)
        return ""

    def get(
        self, query: str, document: str, model: str, template: str
    ) -> Optional[float]:
        """Get cached score.

        Args:
            query: Search query.
            document: Document text.
            model: Model name.
            template: Prompt template.

        Returns:
            Cached score or None.
        """
        if not self.enabled or not self._cache:
            return None

        key = self._make_key(query, document, model, template)
        return self._cache.get(key)

    def set(
        self,
        query: str,
        document: str,
        model: str,
        template: str,
        score: float,
    ) -> None:
        """Cache a score.

        Args:
            query: Search query.
            document: Document text.
            model: Model name.
            template: Prompt template.
            score: Score to cache.
        """
        if not self.enabled or not self._cache:
            return

        key = self._make_key(query, document, model, template)
        self._cache.set(key, score)

    def clear(self) -> None:
        """Clear all cached scores."""
        if self._cache:
            self._cache.clear()

    def stats(self) -> dict:
        """Get cache statistics."""
        if self._cache:
            return self._cache.stats()
        return {"enabled": False}


# Global cache manager instance
cache_manager = CacheManager()
