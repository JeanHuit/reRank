"""Pydantic models for API request/response schemas."""

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


# Request Models
class RerankRequest(BaseModel):
    """Request model for reranking endpoint."""

    query: str = Field(..., min_length=1, description="The search query")
    documents: List[str] = Field(
        ..., min_length=1, description="List of documents to rerank"
    )
    top_n: Optional[int] = Field(
        default=None, ge=1, description="Number of top results to return"
    )
    model: Optional[str] = Field(
        default=None, description="Override model for this request"
    )
    template: Optional[str] = Field(
        default=None, description="Override prompt template for this request"
    )


class CohereRerankRequest(BaseModel):
    """Request model for Cohere-compatible reranking endpoint."""

    query: str = Field(..., min_length=1, description="The search query")
    documents: List[str] = Field(
        ..., min_length=1, description="List of documents to rerank"
    )
    top_n: Optional[int] = Field(
        default=None, ge=1, description="Number of top results to return"
    )
    model: Optional[str] = Field(
        default=None, description="Override model for this request"
    )
    rank_fields: Optional[List[str]] = Field(
        default=None, description="Fields to rank (for structured documents)"
    )
    return_documents: bool = Field(
        default=False, description="Whether to return documents in response"
    )


class ExplainRequest(BaseModel):
    """Request model for explainability endpoint."""

    query: str = Field(..., min_length=1, description="The search query")
    document: str = Field(
        ..., min_length=1, description="Single document to explain"
    )
    model: Optional[str] = Field(
        default=None, description="Override model for this request"
    )
    template: Optional[str] = Field(
        default=None, description="Override prompt template for this request"
    )


# Response Models
class RerankResult(BaseModel):
    """Single reranking result."""

    index: int = Field(..., description="Original document index")
    score: float = Field(..., ge=0.0, le=1.0, description="Relevance score 0-1")
    document: Optional[str] = Field(
        default=None, description="The document (if requested)"
    )


class RerankResponse(BaseModel):
    """Response model for reranking endpoint."""

    results: List[RerankResult] = Field(..., description="Ranked results")
    model: str = Field(..., description="Model used for reranking")
    took_ms: Optional[float] = Field(
        default=None, description="Processing time in milliseconds"
    )


class CohereRerankResult(BaseModel):
    """Single result in Cohere format."""

    index: int = Field(..., description="Original document index")
    relevance_score: float = Field(
        ..., ge=0.0, le=1.0, description="Relevance score"
    )
    document: Optional[Dict[str, str]] = Field(
        default=None, description="Document object (if requested)"
    )


class CohereRerankResponse(BaseModel):
    """Response model for Cohere-compatible endpoint."""

    id: str = Field(..., description="Unique request ID")
    results: List[CohereRerankResult] = Field(..., description="Ranked results")
    meta: Dict[str, Any] = Field(default_factory=dict, description="Metadata")


class ExplainResult(BaseModel):
    """Result with explanation."""

    score: float = Field(..., ge=0.0, le=1.0, description="Relevance score")
    reasoning: str = Field(..., description="Explanation of the score")
    confidence: float = Field(
        ..., ge=0.0, le=1.0, description="Confidence in the score"
    )


class ExplainResponse(BaseModel):
    """Response model for explainability endpoint."""

    result: ExplainResult
    model: str = Field(..., description="Model used")


class ModelInfo(BaseModel):
    """Model information."""

    name: str = Field(..., description="Model name")
    size: Optional[int] = Field(default=None, description="Model size in bytes")
    modified_at: Optional[str] = Field(default=None, description="Last modified")


class ModelsResponse(BaseModel):
    """Response model for model listing endpoint."""

    models: List[str] = Field(..., description="Available model names")


class HealthResponse(BaseModel):
    """Health check response."""

    status: str = Field(..., description="Service status")
    ollama: bool = Field(..., description="Ollama connectivity")
    model: str = Field(..., description="Configured model")
    version: str = Field(..., description="Service version")


class ErrorResponse(BaseModel):
    """Error response model."""

    error: str = Field(..., description="Error message")
    detail: Optional[str] = Field(default=None, description="Error details")
    request_id: Optional[str] = Field(default=None, description="Request ID")
