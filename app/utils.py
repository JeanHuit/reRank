"""Utility functions for the reranking service."""

import json
import re
import time
import uuid
from typing import Any, Dict, Optional, Tuple


def generate_request_id() -> str:
    """Generate a unique request ID."""
    return f"req_{uuid.uuid4().hex[:12]}"


def parse_json_response(response: str) -> Optional[Dict[str, Any]]:
    """Parse JSON from LLM response, handling common formatting issues.

    Args:
        response: Raw response string from LLM.

    Returns:
        Parsed JSON dict or None if parsing fails.
    """
    if not response:
        return None

    # Try direct parsing first
    try:
        return json.loads(response)
    except json.JSONDecodeError:
        pass

    # Try to extract JSON from markdown code blocks
    json_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", response)
    if json_match:
        try:
            return json.loads(json_match.group(1).strip())
        except json.JSONDecodeError:
            pass

    # Try to find JSON object or array
    json_match = re.search(r"\{[\s\S]*\}", response)
    if json_match:
        try:
            return json.loads(json_match.group(0))
        except json.JSONDecodeError:
            pass

    json_match = re.search(r"\[[\s\S]*\]", response)
    if json_match:
        try:
            return json.loads(json_match.group(0))
        except json.JSONDecodeError:
            pass

    return None


def normalize_score(score: float, source_max: float = 100.0) -> float:
    """Normalize score to 0.0-1.0 range.

    Args:
        score: Raw score value.
        source_max: Maximum possible score (10 or 100).

    Returns:
        Normalized score between 0.0 and 1.0.
    """
    if source_max <= 0:
        return 0.0

    normalized = score / source_max
    return max(0.0, min(1.0, normalized))


def detect_score_scale(score: float) -> float:
    """Detect if score is 0-10 or 0-100 scale and return max.

    Args:
        score: Score value to analyze.

    Returns:
        10.0 if score appears to be 0-10, 100.0 if 0-100.
    """
    if 0 <= score <= 10:
        # Could be either scale, but if we see decimals < 1,
        # it's likely already normalized
        if score <= 1.0:
            return 1.0  # Already normalized
        return 10.0
    elif 0 <= score <= 100:
        return 100.0
    else:
        # Out of range, assume 100
        return 100.0


def normalize_auto(score: float) -> float:
    """Automatically detect and normalize score to 0.0-1.0.

    Args:
        score: Raw score value.

    Returns:
        Normalized score between 0.0 and 1.0.
    """
    source_max = detect_score_scale(score)
    return normalize_score(score, source_max)


def sanitize_document(text: str, max_length: int = 10000) -> str:
    """Sanitize document text for prompt injection.

    Args:
        text: Raw document text.
        max_length: Maximum allowed length.

    Returns:
        Sanitized text safe for prompts.
    """
    if not text:
        return ""

    # Truncate to max length
    text = text[:max_length]

    # Remove null bytes
    text = text.replace("\x00", "")

    # Normalize whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text


def calculate_timeout(doc_count: int, base_timeout: int = 120) -> int:
    """Calculate appropriate timeout based on document count.

    Args:
        doc_count: Number of documents to process.
        base_timeout: Base timeout in seconds.

    Returns:
        Calculated timeout in seconds.
    """
    # Scale timeout with document count
    if doc_count <= 5:
        return base_timeout
    elif doc_count <= 20:
        return int(base_timeout * 1.5)
    elif doc_count <= 50:
        return int(base_timeout * 2)
    else:
        return int(base_timeout * 3)


def get_client_ip(headers: Dict[str, str]) -> str:
    """Extract client IP from request headers.

    Args:
        headers: Request headers.

    Returns:
        Client IP address.
    """
    # Check for forwarded headers (reverse proxy)
    forwarded = headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()

    real_ip = headers.get("x-real-ip")
    if real_ip:
        return real_ip

    return headers.get("remote_addr", "unknown")
