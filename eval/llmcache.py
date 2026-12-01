"""LLM client with a persistent cache that lives outside any workspace.

Cache entries keep the *original* call's token counts and latency, so a rerun served from cache reports
the same cost numbers as the run that paid for them (each call record also says whether it was cached).
The cache key is ``LLMClient._cache_key``: provider, model, base URL, temperature, max tokens, seed,
system prompt and full message list.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from opensomem.config import LLMConfig
from opensomem.llm import LLMClient, Usage


@dataclass
class CallStats:
    requests: int = 0        # LLM calls made by the system (cached or not)
    cache_hits: int = 0      # of which served from the persistent cache
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0   # sum of original wall-clock latencies (includes retry backoff)

    def as_dict(self, prefix: str = "") -> dict[str, Any]:
        return {f"{prefix}requests": self.requests, f"{prefix}cache_hits": self.cache_hits,
                f"{prefix}input_tokens": self.input_tokens, f"{prefix}output_tokens": self.output_tokens,
                f"{prefix}latency_s": round(self.latency_s, 3)}


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


class EvalLLMClient(LLMClient):
    def __init__(self, cfg: LLMConfig, *, cache_dir: Path, role: str, seed: int = 0, transport=None,
                 call_log: Callable[[dict[str, Any]], None] | None = None, sleep=time.sleep):
        cfg.cache = False  # the base class's per-workspace cache is replaced by this one
        super().__init__(cfg, seed=seed, cache_dir=None, role=role, transport=transport, sleep=sleep)
        self.eval_cache = Path(cache_dir)
        self.call_log = call_log
        self.calls: list[dict[str, Any]] = []

    def _path(self, key: str) -> Path:
        return self.eval_cache / key[:2] / f"{key}.json"

    def complete(self, system: str, messages: list[dict[str, str]]) -> str:
        key = self._cache_key(system, messages)
        path = self._path(key)
        if path.exists():
            rec = json.loads(path.read_text(encoding="utf-8"))
            self.usage.add(Usage(calls=1, cache_hits=1))
            self._record(key, rec, cached=True)
            return rec["text"]
        tin0, tout0 = self.usage.input_tokens, self.usage.output_tokens
        t0 = time.perf_counter()
        text = super().complete(system, messages)  # raises on failure: nothing is cached
        rec = {"text": text, "input_tokens": self.usage.input_tokens - tin0,
               "output_tokens": self.usage.output_tokens - tout0,
               "latency_s": round(time.perf_counter() - t0, 3), "model": self.name,
               "created": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        atomic_write_text(path, json.dumps(rec, ensure_ascii=False))
        self._record(key, rec, cached=False)
        return text

    def _record(self, key: str, rec: dict[str, Any], *, cached: bool) -> None:
        call = {"role": self.role, "model": self.name, "key": key[:16], "cached": cached,
                "input_tokens": rec.get("input_tokens", 0), "output_tokens": rec.get("output_tokens", 0),
                "latency_s": rec.get("latency_s", 0.0)}
        self.calls.append(call)
        if self.call_log:
            self.call_log(call)

    # Per-question / per-session accounting
    def mark(self) -> int:
        return len(self.calls)

    def since(self, mark: int) -> CallStats:
        st = CallStats()
        for c in self.calls[mark:]:
            st.requests += 1
            st.cache_hits += int(c["cached"])
            st.input_tokens += c["input_tokens"]
            st.output_tokens += c["output_tokens"]
            st.latency_s += c["latency_s"]
        return st
