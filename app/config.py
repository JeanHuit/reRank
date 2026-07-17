"""Configuration module using Pydantic Settings for environment-based configuration."""

from functools import lru_cache
from typing import Optional

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    # Server settings
    host: str = "0.0.0.0"
    port: int = 8000
    log_level: str = "INFO"
    debug: bool = False

    # Ollama settings
    ollama_base_url: str = "http://host.docker.internal:11434"
    rerank_model: str = "qwen3"
    request_timeout: int = 120
    max_concurrency: int = 10

    # Reranker mode: "llm" for LLM-based, "bge" for BAAI BGE reranker
    reranker_mode: str = "llm"  # llm or bge

    # Mode settings
    mode: str = "single"  # single or batch

    # Cache settings
    cache_enabled: bool = True
    cache_size: int = 10000
    cache_ttl: int = 3600

    # Reranking settings
    top_k_default: int = 5
    prompt_template: str = "default"

    # Security settings
    api_key: Optional[str] = None
    cors_origins: str = "*"
    rate_limit_enabled: bool = True
    rate_limit_requests: int = 100
    rate_limit_window: int = 60

    # Explainability
    explain_enabled: bool = False

    # Retry settings
    max_retries: int = 3
    retry_delay: float = 0.5


@lru_cache
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()
