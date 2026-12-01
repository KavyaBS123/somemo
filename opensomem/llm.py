"""Provider-agnostic chat client (stdlib HTTP only).

Providers: ``anthropic``, ``openai``, ``gemini``, ``local`` (any OpenAI-compatible
server: Ollama, vLLM, LM Studio, llama.cpp), and ``scripted`` (deterministic
replay for tests/demos). Features: retries with exponential backoff, token and
cost accounting, on-disk response cache, seeds where the provider supports them.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .config import LLMConfig
from .logs import NULL_LOGGER, JsonlLogger


class LLMError(RuntimeError):
    pass


class RetryableError(LLMError):
    pass


@dataclass
class Usage:
    calls: int = 0
    cache_hits: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0

    def add(self, other: "Usage") -> None:
        for k in ("calls", "cache_hits", "input_tokens", "output_tokens", "cost_usd"):
            setattr(self, k, getattr(self, k) + getattr(other, k))

    def as_dict(self) -> dict[str, Any]:
        return {"calls": self.calls, "cache_hits": self.cache_hits, "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens, "cost_usd": round(self.cost_usd, 6)}


# A transport takes (url, headers, body) and returns parsed JSON or raises.
Transport = Callable[[str, dict[str, str], dict[str, Any], float], dict[str, Any]]


def urllib_transport(url: str, headers: dict[str, str], body: dict[str, Any], timeout: float) -> dict[str, Any]:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"content-type": "application/json", **headers})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode())
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode(errors="replace")[:500]
        if exc.code == 429 or exc.code >= 500:
            raise RetryableError(f"HTTP {exc.code}: {detail}") from exc
        raise LLMError(f"HTTP {exc.code}: {detail}") from exc
    except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
        raise RetryableError(str(exc)) from exc


# --------------------------------------------------------------------- providers

DEFAULT_KEY_ENV = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY",
                   "gemini": "GEMINI_API_KEY", "local": None}


def _key(cfg: LLMConfig) -> str | None:
    env = cfg.api_key_env or DEFAULT_KEY_ENV.get(cfg.provider)
    if not env:
        return None
    key = os.environ.get(env)
    if not key:
        raise LLMError(f"{cfg.provider}: environment variable {env} is not set")
    return key


def build_request(cfg: LLMConfig, system: str, messages: list[dict[str, str]], seed: int):
    p = cfg.provider
    if p == "anthropic":
        url = (cfg.base_url or "https://api.anthropic.com") + "/v1/messages"
        headers = {"x-api-key": _key(cfg) or "", "anthropic-version": "2023-06-01"}
        body = {"model": cfg.model, "max_tokens": cfg.max_tokens, "system": system,
                "messages": messages, "temperature": cfg.temperature}
        if not system:
            del body["system"]
        return url, headers, body
    if p in ("openai", "local"):
        url = (cfg.base_url or ("https://api.openai.com/v1" if p == "openai" else "http://localhost:11434/v1")) \
            + "/chat/completions"
        key = _key(cfg) if p == "openai" or cfg.api_key_env else None
        headers = {"authorization": f"Bearer {key}"} if key else {}
        sys_msg = [{"role": "system", "content": system}] if system else []
        body = {"model": cfg.model, "messages": [*sys_msg, *messages],
                "temperature": cfg.temperature, "seed": seed}
        body["max_completion_tokens" if p == "openai" else "max_tokens"] = cfg.max_tokens
        return url, headers, body
    if p == "gemini":
        url = (cfg.base_url or "https://generativelanguage.googleapis.com/v1beta") \
            + f"/models/{cfg.model}:generateContent"
        headers = {"x-goog-api-key": _key(cfg) or ""}
        body = {**({"systemInstruction": {"parts": [{"text": system}]}} if system else {}),
                "contents": [{"role": "model" if m["role"] == "assistant" else "user",
                              "parts": [{"text": m["content"]}]} for m in messages],
                "generationConfig": {"temperature": cfg.temperature, "maxOutputTokens": cfg.max_tokens,
                                     "seed": seed}}
        return url, headers, body
    raise LLMError(f"unknown provider {p!r}")


def parse_response(provider: str, data: dict[str, Any]) -> tuple[str, int, int]:
    if provider == "anthropic":
        text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
        u = data.get("usage", {})
        return text, u.get("input_tokens", 0), u.get("output_tokens", 0)
    if provider in ("openai", "local"):
        text = data["choices"][0]["message"].get("content") or ""
        u = data.get("usage") or {}
        return text, u.get("prompt_tokens", 0), u.get("completion_tokens", 0)
    if provider == "gemini":
        cands = data.get("candidates") or [{}]
        parts = cands[0].get("content", {}).get("parts", [])
        u = data.get("usageMetadata", {})
        return "".join(p.get("text", "") for p in parts), u.get("promptTokenCount", 0), u.get("candidatesTokenCount", 0)
    raise LLMError(f"unknown provider {provider!r}")


# ------------------------------------------------------------------------ client

class LLMClient:
    def __init__(self, cfg: LLMConfig, *, seed: int = 0, cache_dir: Path | None = None,
                 pricing: dict[str, dict[str, float]] | None = None, logger: JsonlLogger = NULL_LOGGER,
                 role: str = "", transport: Transport | None = None,
                 script: list[str] | Callable[[str, list[dict[str, str]]], str] | None = None,
                 sleep: Callable[[float], None] = time.sleep):
        self.cfg, self.seed, self.role = cfg, seed, role
        self.cache_dir = Path(cache_dir) if (cache_dir and cfg.cache and cfg.provider != "scripted") else None
        self.pricing = pricing or {}
        self.logger = logger
        self.transport = transport or urllib_transport
        self.sleep = sleep
        self.usage = Usage()
        self._script = script
        self._script_pos = 0

    @property
    def name(self) -> str:
        return f"{self.cfg.provider}/{self.cfg.model}"

    def _cache_key(self, system: str, messages: list[dict[str, str]]) -> str:
        blob = json.dumps({"p": self.cfg.provider, "m": self.cfg.model, "u": self.cfg.base_url,
                           "t": self.cfg.temperature, "x": self.cfg.max_tokens, "s": self.seed,
                           "sys": system, "msgs": messages}, sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()

    def _cost(self, tin: int, tout: int) -> float:
        price = self.pricing.get(self.cfg.model)
        if not price:
            return 0.0
        return tin / 1e6 * price.get("input", 0.0) + tout / 1e6 * price.get("output", 0.0)

    def _scripted(self, system: str, messages: list[dict[str, str]]) -> str:
        if callable(self._script):
            return self._script(system, messages)
        if self._script is None or self._script_pos >= len(self._script):
            raise LLMError("scripted LLM ran out of responses")
        out = self._script[self._script_pos]
        self._script_pos += 1
        return out

    def complete(self, system: str, messages: list[dict[str, str]]) -> str:
        t0 = time.time()
        key = self._cache_key(system, messages)
        cpath = self.cache_dir / key[:2] / f"{key}.json" if self.cache_dir else None
        if cpath and cpath.exists():
            hit = json.loads(cpath.read_text())
            self.usage.add(Usage(calls=1, cache_hits=1))
            self.logger.log("llm", "call", role=self.role, model=self.name, cache=True, key=key[:16])
            return hit["text"]

        if self.cfg.provider == "scripted":
            text, tin, tout = self._scripted(system, messages), 0, 0
            tin = (len(system) + sum(len(m["content"]) for m in messages)) // 4
            tout = len(text) // 4
        else:
            url, headers, body = build_request(self.cfg, system, messages, self.seed)
            attempt = 0
            while True:
                try:
                    data = self.transport(url, headers, body, self.cfg.timeout_s)
                    break
                except RetryableError as exc:
                    attempt += 1
                    if attempt > self.cfg.max_retries:
                        raise LLMError(f"{self.name}: giving up after {attempt} attempts: {exc}") from exc
                    delay = min(60.0, 2 ** attempt)
                    self.logger.log("llm", "retry", role=self.role, model=self.name, attempt=attempt,
                                    delay=delay, error=str(exc)[:300])
                    self.sleep(delay)
            text, tin, tout = parse_response(self.cfg.provider, data)

        cost = self._cost(tin, tout)
        self.usage.add(Usage(calls=1, input_tokens=tin, output_tokens=tout, cost_usd=cost))
        self.logger.log("llm", "call", role=self.role, model=self.name, cache=False, key=key[:16],
                        input_tokens=tin, output_tokens=tout, cost_usd=cost, latency_s=round(time.time() - t0, 3))
        if cpath:
            cpath.parent.mkdir(parents=True, exist_ok=True)
            cpath.write_text(json.dumps({"text": text, "input_tokens": tin, "output_tokens": tout}))
        return text


def make_client(cfg: LLMConfig, *, seed: int, workspace_meta: Path | None, pricing, logger, role: str,
                **kw) -> LLMClient:
    cache = workspace_meta / "cache" / "llm" if workspace_meta else None
    if cfg.provider == "scripted" and "script" not in kw and cfg.script_file:
        sf = Path(cfg.script_file)
        if not sf.is_absolute() and workspace_meta is not None and not sf.exists():
            sf = workspace_meta.parent / sf
        kw["script"] = json.loads(sf.read_text(encoding="utf-8"))
    return LLMClient(cfg, seed=seed, cache_dir=cache, pricing=pricing, logger=logger, role=role, **kw)
