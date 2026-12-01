"""HTTP transport for the evaluation: classifies failures and counts requests.

* A **daily-quota** failure raises :class:`QuotaExhausted` (an ``LLMError`` that is *not* retryable), so
  ``LLMClient`` gives up immediately instead of backing off, and the harness stops with progress saved.
* Other 429s, 408 and 5xx raise ``RetryableError`` (``LLMClient`` retries them with backoff).

How a provider words a daily-quota 429 is not standardized, so detection is a heuristic (all patterns are
configurable), checked in this order on a 429's body and headers:

1. ``daily_patterns`` ("daily", "per day", Gemini's ``...PerDay...`` quota IDs) or a ``Retry-After`` longer than
   ``max_retry_after_s``  -> stop.
2. ``transient_patterns`` (per-minute/per-second limits, Gemini's ``...PerMinute...``)  -> retry. Needed because
   Gemini's free tier answers a per-minute limit with RESOURCE_EXHAUSTED / "You exceeded your current quota".
3. ``fatal_patterns`` (account-level wording: insufficient_quota, credits, billing, RESOURCE_EXHAUSTED)  -> stop.
4. anything else  -> retry.

HTTP 402 always stops. The full error body is included in the exception so real quota errors can be used to
tune the patterns.
"""
from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from typing import Any, Callable

from opensomem.llm import LLMError, RetryableError

DEFAULT_DAILY_PATTERNS = [r"daily", r"per[ _-]?day", r"/day\b", r"\bRPD\b"]
DEFAULT_TRANSIENT_PATTERNS = [r"per[ _-]?minute", r"per[ _-]?second", r"/min\b", r"\bRPM\b", r"\bTPM\b"]
DEFAULT_FATAL_PATTERNS = [r"insufficient_quota", r"exceeded your current quota", r"RESOURCE_EXHAUSTED",
                          r"out of credits", r"credit balance", r"billing"]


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
                        max_retry_after_s: float, daily_patterns: list[str] | None = None,
                        transient_patterns: list[str] | None = None) -> LLMError:
    detail = f"HTTP {code}: {body[:800]}"
    if code == 402:
        return QuotaExhausted(detail)
    if code == 429:
        ra = _retry_after(headers)
        blob = body + " " + " ".join(f"{k}: {v}" for k, v in headers.items())
        hit = lambda pats: any(re.search(p, blob, re.I) for p in pats)
        ra_note = f" (Retry-After: {ra:g}s)" if ra is not None else ""
        if (ra is not None and ra > max_retry_after_s) or hit(DEFAULT_DAILY_PATTERNS if daily_patterns is None
                                                               else daily_patterns):
            return QuotaExhausted(detail + ra_note)
        if hit(DEFAULT_TRANSIENT_PATTERNS if transient_patterns is None else transient_patterns):
            return RetryableError(detail)
        if hit(fatal_patterns):
            return QuotaExhausted(detail + ra_note)
        return RetryableError(detail)
    if code == 408 or code >= 500:
        return RetryableError(detail)
    return LLMError(detail)


class HTTPTransport:
    """``(url, headers, body, timeout) -> json``; counts requests actually sent."""

    def __init__(self, *, fatal_patterns: list[str] | None = None, max_retry_after_s: float = 600.0,
                 daily_patterns: list[str] | None = None, transient_patterns: list[str] | None = None,
                 opener: Callable[..., Any] = urllib.request.urlopen):
        self.fatal_patterns = list(DEFAULT_FATAL_PATTERNS if fatal_patterns is None else fatal_patterns)
        self.daily_patterns = list(DEFAULT_DAILY_PATTERNS if daily_patterns is None else daily_patterns)
        self.transient_patterns = list(DEFAULT_TRANSIENT_PATTERNS if transient_patterns is None else transient_patterns)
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
                                      max_retry_after_s=self.max_retry_after_s, daily_patterns=self.daily_patterns,
                                      transient_patterns=self.transient_patterns) from exc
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
