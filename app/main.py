"""Main application entry point for the LLM Reranking Service."""

import logging
import time
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware

from app import __version__
from app.api import router
from app.config import get_settings
from app.logging_config import setup_logging
from app.metrics import metrics
from app.ollama import ollama_client
from app.reranker import ModelNotAvailableError, RerankingError
from app.utils import generate_request_id, get_client_ip

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager for startup/shutdown events."""
    # Startup
    settings = get_settings()
    setup_logging(level=settings.log_level)

    logger.info(f"Starting LLM Reranking Service v{__version__}")
    logger.info(f"Ollama URL: {settings.ollama_base_url}")
    logger.info(f"Model: {settings.rerank_model}")
    logger.info(f"Cache: {'enabled' if settings.cache_enabled else 'disabled'}")

    # Check Ollama connectivity
    ollama_healthy = await ollama_client.health_check()
    if ollama_healthy:
        logger.info("Ollama connection successful")
    else:
        logger.warning(
            "Ollama not available at startup - will retry on requests"
        )

    yield

    # Shutdown
    logger.info("Shutting down LLM Reranking Service")
    await ollama_client.close()


def create_app() -> FastAPI:
    """Create and configure the FastAPI application.

    Returns:
        Configured FastAPI application instance.
    """
    settings = get_settings()

    app = FastAPI(
        title="LLM Reranking Service",
        description=(
            "Production-grade LLM-powered reranking service using Ollama. "
            "Compatible with Dify and Cohere rerank APIs."
        ),
        version=__version__,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        lifespan=lifespan,
    )

    # CORS middleware
    cors_origins = (
        settings.cors_origins.split(",")
        if settings.cors_origins != "*"
        else ["*"]
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Request tracking middleware
    @app.middleware("http")
    async def add_request_context(request: Request, call_next):
        """Add request ID and track metrics."""
        request_id = generate_request_id()
        request.state.request_id = request_id

        client_ip = get_client_ip(dict(request.headers))
        request.state.client_ip = client_ip

        start_time = time.time()

        # Track active requests
        metrics.set_active_requests(1)

        try:
            response = await call_next(request)
        finally:
            duration = time.time() - start_time
            metrics.set_active_requests(0)

            # Record metrics
            metrics.record_request(
                method=request.method,
                endpoint=request.url.path,
                status=response.status_code,
                duration=duration,
            )

            # Add headers
            response.headers["X-Request-ID"] = request_id
            response.headers["X-Response-Time"] = f"{duration:.3f}s"

        return response

    # Include API routes
    app.include_router(router)

    # Exception handlers
    @app.exception_handler(RerankingError)
    async def reranking_error_handler(request: Request, exc: RerankingError):
        """Handle reranking errors."""
        request_id = getattr(request.state, "request_id", None)
        metrics.record_error("reranking_error")
        return HTTPException(
            status_code=500,
            detail={
                "error": str(exc),
                "request_id": request_id,
            },
        )

    @app.exception_handler(ModelNotAvailableError)
    async def model_error_handler(request: Request, exc: ModelNotAvailableError):
        """Handle model not available errors."""
        metrics.record_error("model_not_available")
        return HTTPException(
            status_code=400,
            detail={
                "error": f"Model not available: {exc}",
            },
        )

    return app


app = create_app()


def main():
    """Run the application with uvicorn."""
    settings = get_settings()

    uvicorn.run(
        "app.main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.debug,
        log_level=settings.log_level.lower(),
        access_log=True,
    )


if __name__ == "__main__":
    main()
