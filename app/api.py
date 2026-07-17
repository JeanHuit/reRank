"""API routes for the reranking service."""

import logging
import time
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse

from app.config import Settings, get_settings
from app.metrics import metrics
from app.models import (
    CohereRerankRequest,
    CohereRerankResponse,
    CohereRerankResult,
    ErrorResponse,
    ExplainRequest,
    ExplainResponse,
    ExplainResult,
    HealthResponse,
    ModelsResponse,
    RerankRequest,
    RerankResponse,
    RerankResult,
)
from app.ollama import ollama_client
from app.reranker import (
    ModelNotAvailableError,
    RerankingError,
    reranker,
)
from app.utils import generate_request_id, get_client_ip

logger = logging.getLogger(__name__)

router = APIRouter()


# Health endpoints
@router.get(
    "/health",
    response_model=HealthResponse,
    tags=["Health"],
    summary="Health check",
)
async def health_check():
    """Check service and Ollama health."""
    from app import __version__

    ollama_healthy = await ollama_client.health_check()
    metrics.set_ollama_healthy(ollama_healthy)

    return HealthResponse(
        status="healthy" if ollama_healthy else "degraded",
        ollama=ollama_healthy,
        model=get_settings().rerank_model,
        version=__version__,
    )


@router.get(
    "/ready",
    tags=["Health"],
    summary="Readiness check",
)
async def readiness_check():
    """Check if service is ready to handle requests."""
    ollama_healthy = await ollama_client.health_check()

    if not ollama_healthy:
        raise HTTPException(status_code=503, detail="Service not ready")

    return {"status": "ready"}


@router.get(
    "/live",
    tags=["Health"],
    summary="Liveness check",
)
async def liveness_check():
    """Simple liveness check."""
    return {"status": "alive"}


@router.get(
    "/metrics",
    tags=["Monitoring"],
    summary="Prometheus metrics",
)
async def get_metrics():
    """Get Prometheus metrics."""
    metrics_output = metrics.get_metrics()
    return Response(
        content=metrics_output,
        media_type=metrics.get_content_type(),
    )


# Model endpoints
@router.get(
    "/models",
    response_model=ModelsResponse,
    tags=["Models"],
    summary="List available models",
)
async def list_models():
    """List all available Ollama models."""
    try:
        models = await ollama_client.list_models()
        model_names = [m.get("name", "unknown") for m in models]
        return ModelsResponse(models=model_names)
    except Exception as e:
        logger.error(f"Failed to list models: {e}")
        raise HTTPException(
            status_code=500, detail=f"Failed to list models: {e}"
        )


# Dify-compatible rerank endpoint
@router.post(
    "/rerank",
    response_model=RerankResponse,
    tags=["Rerank"],
    summary="Rerank documents (Dify compatible)",
    responses={
        400: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
    },
)
async def rerank(request: RerankRequest, req: Request):
    """Rerank documents for a query (Dify compatible format).

    This endpoint is compatible with Dify's custom reranking model API.
    """
    request_id = getattr(req.state, "request_id", "unknown")
    settings = get_settings()

    # Use request-specific settings or defaults
    model = request.model or settings.rerank_model
    template = request.template or settings.prompt_template
    top_n = request.top_n or settings.top_k_default

    # Validate model if specified
    if request.model:
        if not await reranker.validate_model(model):
            raise HTTPException(
                status_code=400,
                detail=f"Model '{model}' is not available",
            )

    try:
        # Perform reranking
        results = await reranker.rerank_documents(
            query=request.query,
            documents=request.documents,
            top_n=top_n,
            model=model,
            template=template,
        )

        # Build response with document content
        result_objects = []
        for result in results:
            idx = result["index"]
            result_obj = RerankResult(
                index=idx,
                score=result["score"],
                document=request.documents[idx],
            )
            result_objects.append(result_obj)

        return RerankResponse(
            results=result_objects,
            model=model,
        )

    except RerankingError as e:
        logger.error(f"Reranking failed: {e}")
        metrics.record_error("reranking_failed")
        raise HTTPException(status_code=500, detail=str(e))
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        metrics.record_error("unexpected_error")
        raise HTTPException(status_code=500, detail="Internal server error")


# Cohere-compatible rerank endpoint
@router.post(
    "/v2/rerank",
    response_model=CohereRerankResponse,
    tags=["Rerank"],
    summary="Rerank documents (Cohere compatible)",
    responses={
        400: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
    },
)
async def rerank_v2(request: CohereRerankRequest, req: Request):
    """Rerank documents for a query (Cohere compatible format).

    This endpoint is compatible with Cohere's rerank API.
    """
    request_id = getattr(req.state, "request_id", "unknown")
    settings = get_settings()

    # Use request-specific settings or defaults
    model = request.model or settings.rerank_model
    template = settings.prompt_template
    top_n = request.top_n or settings.top_k_default

    try:
        # Perform reranking
        results = await reranker.rerank_documents(
            query=request.query,
            documents=request.documents,
            top_n=top_n,
            model=model,
            template=template,
        )

        # Build Cohere-compatible response
        cohere_results = []
        for result in results:
            idx = result["index"]
            cohere_result = CohereRerankResult(
                index=idx,
                relevance_score=result["score"],
            )

            # Include document if requested
            if request.return_documents:
                cohere_result.document = {
                    "text": request.documents[idx],
                }

            cohere_results.append(cohere_result)

        return CohereRerankResponse(
            id=request_id,
            results=cohere_results,
            meta={"api_version": "1", "billed_units": {"search_units": 1}},
        )

    except RerankingError as e:
        logger.error(f"Reranking failed: {e}")
        metrics.record_error("reranking_failed")
        raise HTTPException(status_code=500, detail=str(e))
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        metrics.record_error("unexpected_error")
        raise HTTPException(status_code=500, detail="Internal server error")


# Explainability endpoint
@router.post(
    "/explain",
    response_model=ExplainResponse,
    tags=["Explain"],
    summary="Explain document relevance",
    responses={
        400: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
    },
)
async def explain(request: ExplainRequest, req: Request):
    """Get explanation for document relevance scoring.

    This endpoint provides detailed reasoning for why a document
    was scored a certain way. Disabled by default.
    """
    settings = get_settings()

    if not settings.explain_enabled:
        raise HTTPException(
            status_code=404,
            detail="Explain endpoint is disabled. Set EXPLAIN_ENABLED=true to enable.",
        )

    model = request.model or settings.rerank_model
    template = request.template or settings.prompt_template

    try:
        result = await reranker.explain(
            query=request.query,
            document=request.document,
            model=model,
            template=template,
        )

        return ExplainResponse(
            result=ExplainResult(**result),
            model=model,
        )

    except RerankingError as e:
        logger.error(f"Explain failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")
