# LLM Reranking Service

Production-grade reranking service using Ollama. Supports both LLM-based reasoning and BAAI BGE reranker models. Compatible with Dify and Cohere rerank APIs.

## Why This Exists

Modern retrieval-augmented generation (RAG) pipelines often retrieve too many documents, diluting context and confusing the LLM. A reranker solves this by intelligently re-scoring and ordering documents based on their relevance to the query, keeping only the most useful ones.

This service was built to provide a self-hosted, flexible reranking solution that works with local Ollama models. It's designed for developers who want the benefits of reranking without relying on external APIs or proprietary services.

## Features

- **Dual reranker support**: LLM reasoning OR BAAI BGE reranker models
- **Auto-detection**: Automatically detects model type from name
- **Dual API compatibility**: Dify (`/rerank`) and Cohere (`/v2/rerank`)
- **Configurable prompt templates**: default, concise, legal, academic, code, search
- **In-memory caching** with LRU eviction and TTL
- **Prometheus metrics** for monitoring
- **Structured JSON logging**
- **Docker support** with multi-stage builds
- **Auto-normalization** of scores (0-10, 0-100 → 0.0-1.0)

## Quick Start

See [deploy.md](deploy.md) for full deployment instructions.

## API Usage

### Rerank (Dify Compatible)

```bash
curl -X POST http://localhost:8000/rerank \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What is machine learning?",
    "documents": [
      "Machine learning is a subset of AI...",
      "Python is a programming language...",
      "Deep learning uses neural networks..."
    ],
    "top_n": 2
  }'
```

### Rerank (Cohere Compatible)

```bash
curl -X POST http://localhost:8000/v2/rerank \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What is machine learning?",
    "documents": [
      "Machine learning is a subset of AI...",
      "Python is a programming language...",
      "Deep learning uses neural networks..."
    ],
    "top_n": 2,
    "return_documents": true
  }'
```

### Other Endpoints

```bash
GET /models    # List available models
GET /health    # Full health check
GET /ready     # Readiness probe
GET /live      # Liveness probe
GET /metrics   # Prometheus metrics
```

## Reranker Models

### BAAI BGE Reranker Models (Recommended)

| Model | Pulls | Size | Description |
|-------|-------|------|-------------|
| `qllama/bge-reranker-v2-m3` | 276K | 559MB | Best performance, multilingual |
| `xitao/bge-reranker-v2-m3` | 30K | 559MB | Alternative v2-m3 |
| `qllama/bge-reranker-large` | 10K | 604MB | High accuracy |
| `bbjson/bge-reranker-base` | 1.6K | 67MB | Fast, lightweight |
| `hans-tech/bge-reranker-v2-m3` | 610 | 559MB | Alternative |

### LLM-Based Models

| Model | Description |
|-------|-------------|
| `qwen3` | General purpose |
| `llama3` | Meta's LLaMA |
| `gemma3` | Google's Gemma |
| `mistral` | Mistral AI |

## Prompt Templates (LLM Mode)

- **default**: General-purpose reranking
- **concise**: Minimal, fast responses
- **legal**: Legal document analysis
- **academic**: Scholarly content evaluation
- **code**: Programming code relevance
- **search**: Web search result ranking

## Project Structure

```
newRank/
├── app/
│   ├── __init__.py
│   ├── main.py          # Application entry point
│   ├── api.py           # API routes
│   ├── config.py        # Configuration
│   ├── models.py        # Pydantic models
│   ├── reranker.py      # Core reranking engine
│   ├── ollama.py        # Ollama client
│   ├── prompts.py       # Prompt templates
│   ├── cache.py         # Caching layer
│   ├── metrics.py       # Prometheus metrics
│   ├── logging_config.py # Structured logging
│   └── utils.py         # Utility functions
├── tests/
│   ├── test_basic.py
│   ├── test_api.py
│   └── test_reranker.py
├── Dockerfile
├── docker-compose.yml
├── docker-compose.override.yml
├── .env.example
├── requirements.txt
└── README.md
```

## License

MIT

---

*Built with love by AI using [opencode](https://opencode.ai) #opencode*
