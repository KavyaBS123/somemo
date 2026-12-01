"""HTTP transport for the evaluation: classifies failures and counts requests.

* A **daily-quota** failure raises :class:`QuotaExhausted` (an ``LLMError`` that is *not* retryable), so
  ``LLMClient`` gives up immediately instead of backing off, and the harness stops with progress saved.
* Other 429s, 408 and 5xx raise ``RetryableError`` (``LLMClient`` retries them with backoff).

How a provider words a daily-quota 429 is not standardized and was not observed against the NVIDIA
endpoint while writing this, so detection is a heuristic: HTTP 402, a ``Retry-After`` longer than
``max_retry_after_s``, or a 429 body/header matching one of ``fatal_patterns`` (configurable). The full
error body is included in the exception so the first real quota error can be used to tune the patterns.
"""
from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from typing import Any, Callable

from somem.llm import LLMError, RetryableError

DEFAULT_FATAL_PATTERNS = [r"daily", r"per[ _-]?day", r"/day\b", r"insufficient_quota", r"exceeded your current quota",
                          r"RESOURCE_EXHAUSTED", r"out of credits", r"credit balance", r"billing"]


class QuotaExhausted(LLMError):
    """Daily/account quota is used up: retrying today will not help."""


def _retry_after(headers: dict[str, str]) -> float | None:
    for k, v in headers.items():
        if k.lower() == "retry-after":
            try:
                return float(v)
            except ValueError:
                return None
    return None


def classify_http_error(code: int, body: str, headers: dict[str, str], *, fatal_patterns: list[str],
                        max_retry_after_s: float) -> LLMError:
    detail = f"HTTP {code}: {body[:800]}"
    if code == 402:
        return QuotaExhausted(detail)
    if code == 429:
        ra = _retry_after(headers)
        blob = body + " " + " ".join(f"{k}: {v}" for k, v in headers.items())
        if (ra is not None and ra > max_retry_after_s) or any(re.search(p, blob, re.I) for p in fatal_patterns):
            return QuotaExhausted(detail + (f" (Retry-After: {ra:g}s)" if ra is not None else ""))
        return RetryableError(detail)
    if code == 408 or code >= 500:
        return RetryableError(detail)
    return LLMError(detail)


class HTTPTransport:
    """``(url, headers, body, timeout) -> json``; counts requests actually sent."""

    def __init__(self, *, fatal_patterns: list[str] | None = None, max_retry_after_s: float = 600.0,
                 opener: Callable[..., Any] = urllib.request.urlopen):
        self.fatal_patterns = list(DEFAULT_FATAL_PATTERNS if fatal_patterns is None else fatal_patterns)
        self.max_retry_after_s = max_retry_after_s
        self.opener = opener
        self.requests = 0

    def __call__(self, url: str, headers: dict[str, str], body: dict[str, Any], timeout: float) -> dict[str, Any]:
        req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                     headers={"content-type": "application/json", **headers})
        self.requests += 1
        try:
            with self.opener(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode())
        except urllib.error.HTTPError as exc:
            text = exc.read().decode(errors="replace") if exc.fp else ""
            hdrs = dict(exc.headers.items()) if exc.headers else {}
            raise classify_http_error(exc.code, text, hdrs, fatal_patterns=self.fatal_patterns,
                                      max_retry_after_s=self.max_retry_after_s) from exc
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            raise RetryableError(str(exc)) from exc
        except json.JSONDecodeError as exc:
            raise RetryableError(f"invalid JSON response: {exc}") from exc


class CountingTransport:
    """Wraps any transport callable to count requests (used for injected/fake transports)."""

    def __init__(self, inner: Callable[..., dict[str, Any]]):
        self.inner, self.requests = inner, 0

    def __call__(self, url, headers, body, timeout):
        self.requests += 1
        return self.inner(url, headers, body, timeout)


class RetryingTransport:
    """Retries ``RetryableError`` with exponential backoff (``LLMClient`` does this itself; embeddings do not).
    ``QuotaExhausted`` and other ``LLMError``s pass straight through."""

    def __init__(self, inner, *, max_retries: int = 5, sleep: Callable[[float], None] = time.sleep):
        self.inner, self.max_retries, self.sleep = inner, max_retries, sleep

    def __call__(self, url, headers, body, timeout):
        attempt = 0
        while True:
            try:
                return self.inner(url, headers, body, timeout)
            except RetryableError as exc:
                attempt += 1
                if attempt > self.max_retries:
                    raise LLMError(f"embeddings: giving up after {attempt} attempts: {exc}") from exc
                self.sleep(min(60.0, 2 ** attempt))
