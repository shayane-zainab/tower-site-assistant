"""One shared Gemini chat model with a client-side rate limiter and retry on free-tier 429s."""

from __future__ import annotations

import re
import time
from functools import lru_cache

from langchain_core.rate_limiters import InMemoryRateLimiter

from .config import LLM_MODEL, REQUESTS_PER_MINUTE, VISION_MODEL, require_api_key

BUSY_MARKERS = ("429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE", "overloaded",
                # transient network failures
                "Server disconnected", "getaddrinfo", "ConnectError", "Connection reset", "timed out",
                "RemoteProtocolError")


def with_retry(call, retries: int = 4):
    """Run call(); on a per-minute quota error or an overloaded model, wait as suggested and retry."""
    for attempt in range(retries + 1):
        try:
            return call()
        except Exception as exc:
            msg = str(exc)
            if attempt == retries or not any(s in msg for s in BUSY_MARKERS):
                raise
            hint = re.search(r"retry in (\d+(?:\.\d+)?)\s*s", msg, re.IGNORECASE)
            time.sleep(min(float(hint.group(1)) + 1 if hint else 15 * (attempt + 1), 65))


@lru_cache(maxsize=1)
def rate_limiter() -> InMemoryRateLimiter:
    # Shared by every model instance, so agent turns and vision checks together stay under the quota.
    return InMemoryRateLimiter(requests_per_second=REQUESTS_PER_MINUTE / 60.0, check_every_n_seconds=0.2,
                               max_bucket_size=2)


@lru_cache(maxsize=4)
def get_llm(model: str = LLM_MODEL, temperature: float = 0.0):
    require_api_key()
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(model=model, temperature=temperature, rate_limiter=rate_limiter(),
                                  max_retries=2, timeout=90)


def get_vision_llm():
    return get_llm(VISION_MODEL)
