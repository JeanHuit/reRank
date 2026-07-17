# Deployment Guide

This guide covers deploying the LLM Reranking Service.

## Prerequisites

- Docker Desktop (Windows/Mac) or Docker (Linux)
- Ollama running with at least one model downloaded

## 1. Clone and configure

```bash
git clone <repository-url>
cd newRank
cp .env.example .env
```

## 2. Edit `.env` for your setup

```env
# Point to your existing Ollama instance
OLLAMA_BASE_URL=http://host.docker.internal:11434

# Choose your model and mode
RERANKER_MODE=bge  # or "llm" for LLM-based
RERANK_MODEL=qllama/bge-reranker-v2-m3
```

## 3. Pull the BGE reranker model

```bash
# Pull from Ollama
ollama pull qllama/bge-reranker-v2-m3

# Or other BGE models:
# ollama pull qllama/bge-reranker-large
# ollama pull bbjson/bge-reranker-base
# ollama pull xitao/bge-reranker-v2-m3
```

## 4. Run with Docker

```bash
# Production mode
docker compose up -d

# Development mode (with hot reload)
docker compose -f docker-compose.yml -f docker-compose.override.yml up
```

## 5. Verify

```bash
curl http://localhost:8000/health
```

## Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `HOST` | `0.0.0.0` | Server bind host |
| `PORT` | `8000` | Server port |
| `LOG_LEVEL` | `INFO` | Logging level |
| `OLLAMA_BASE_URL` | `http://host.docker.internal:11434` | Ollama API URL |
| `RERANKER_MODE` | `auto` | `llm`, `bge`, or `auto` |
| `RERANK_MODEL` | `qllama/bge-reranker-v2-m3` | Model to use |
| `REQUEST_TIMEOUT` | `120` | Timeout in seconds |
| `MAX_CONCURRENCY` | `10` | Max concurrent requests |
| `CACHE_ENABLED` | `true` | Enable caching |
| `CACHE_SIZE` | `10000` | Max cache entries |
| `CACHE_TTL` | `3600` | Cache TTL in seconds |
| `TOP_K_DEFAULT` | `5` | Default top_n |
| `PROMPT_TEMPLATE` | `default` | Default prompt template |
| `API_KEY` | (none) | API key for auth |
| `CORS_ORIGINS` | `*` | Allowed CORS origins |
| `EXPLAIN_ENABLED` | `false` | Enable /explain endpoint |

## Docker Networking

### Windows Docker Desktop

The service connects to Ollama via `host.docker.internal`. This automatically resolves to the host machine.

### Linux

On Linux, use the host network or set:

```env
OLLAMA_BASE_URL=http://host.docker.internal:11434
# or
OLLAMA_BASE_URL=http://172.17.0.1:11434
```

### Container-to-Container

If Ollama runs in Docker:

```env
OLLAMA_BASE_URL=http://ollama:11434
```

Add to `docker-compose.yml`:

```yaml
networks:
  default:
    external: true
    name: ollama-network
```

## Dify Integration

1. Go to **Settings > Model Provider**
2. Add **Custom Rerank Model**
3. Set API endpoint: `http://your-server:8000/rerank`
4. Configure authentication if needed

## Development

```bash
# Install dependencies
pip install -r requirements.txt

# Run locally
uvicorn app.main:app --reload

# Run tests
pytest tests/ -v
```
