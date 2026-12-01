"""Retrieval over Topic paragraphs and Source records: BM25 and dense embeddings."""
from __future__ import annotations

import calendar
import fnmatch
import hashlib
import json
import math
import os
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .config import Config, EmbeddingConfig
from .llm import LLMError, urllib_transport
from .markdown import plain_text
from .source import SourceStore
from .workspace import file_hashes, load_topics

TOKEN_RE = re.compile(r"\w+", re.UNICODE)
STOP = set("a an and are as at be but by for from has have he her his i in is it its me my of on or our "
           "she so that the their them they this to was we were will with you your".split())


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOP]


@dataclass
class Passage:
    kind: str            # topic | source
    path: str
    line: int
    id: str              # paragraph ID or Source ID
    text: str            # text shown to the agent
    index_text: str      # text that gets indexed
    dates: list[str] = field(default_factory=list)

    @property
    def location(self) -> str:
        return f"{self.path}:{self.line}#^{self.id}" if self.kind == "topic" else f"{self.path}:{self.line} ({self.id})"


def build_corpus(root: Path) -> list[Passage]:
    out: list[Passage] = []
    for path, doc in load_topics(root).items():
        for i, b in enumerate(doc.blocks):
            if b.kind != "para" or not b.pid:
                continue
            dates: list[str] = []
            for _, _, ev in doc.evidence_for(b):
                if ev and ev.time and ev.time not in dates:
                    dates.append(ev.time)
            heads = " / ".join(doc.heading_path(i))
            out.append(Passage("topic", path, b.line, b.pid, b.text,
                               f"{heads} {plain_text(b.text)}", dates))
    store = SourceStore(root)
    line_of: dict[str, int] = {}
    for rel in {r.path for r in store.records().values()}:
        for n, line in enumerate((Path(root) / rel).read_text(encoding="utf-8").splitlines(), 1):
            if line.startswith("## D"):
                line_of.setdefault(line[3:].strip(), n)
    for sid, r in sorted(store.records().items(), key=lambda kv: (kv[1].session, kv[1].index)):
        out.append(Passage("source", r.path, line_of.get(sid, 0), sid,
                           f"[{sid}] {r.speaker} ({r.observed}): {r.text}", f"{r.speaker} {r.text}", [r.date]))
    return out


# ------------------------------------------------------------------- date filter

def _bounds(value: str) -> tuple[str, str] | None:
    v = value.strip()[:10]
    m = re.match(r"^(\d{4})(?:-(\d{2})(?:-(\d{2}))?)?$", v)
    if not m:
        return None
    y, mo, d = m.groups()
    if d:
        return v, v
    if mo:
        last = calendar.monthrange(int(y), int(mo))[1]
        return f"{y}-{mo}-01", f"{y}-{mo}-{last:02d}"
    return f"{y}-01-01", f"{y}-12-31"


def date_overlaps(dates: list[str], date_range: Any) -> bool:
    if isinstance(date_range, str):
        lo_s, _, hi_s = date_range.partition("..")
        date_range = [lo_s, hi_s or lo_s]
    lo = _bounds(date_range[0]) if date_range[0] else ("0000-01-01", "0000-01-01")
    hi = _bounds(date_range[1]) if len(date_range) > 1 and date_range[1] else ("9999-12-31", "9999-12-31")
    if lo is None or hi is None:
        raise ValueError(f"bad date_range {date_range!r}; use [\"YYYY[-MM[-DD]]\", \"YYYY[-MM[-DD]]\"]")
    r_start, r_end = lo[0], hi[1]
    for d in dates:
        b = _bounds(d)
        if b and b[0] <= r_end and b[1] >= r_start:
            return True
    return False


def path_matches(path: str, pattern: str | None) -> bool:
    if not pattern:
        return True
    pattern = pattern.strip().lstrip("./")
    return path.startswith(pattern) or fnmatch.fnmatch(path, pattern)


# -------------------------------------------------------------------------- BM25

class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(d) for d in docs]
        self.len = [len(d) for d in docs]
        self.avg = sum(self.len) / len(docs) if docs else 0.0
        df = Counter(t for d in docs for t in set(d))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: list[str]) -> list[float]:
        out = []
        for tf, dl in zip(self.tf, self.len):
            s = 0.0
            for t in query:
                f = tf.get(t)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / (self.avg or 1)))
            out.append(s)
        return out


# -------------------------------------------------------------------- embeddings

class HashingEmbedder:
    """Deterministic, offline embedding: hashed word unigrams + char trigrams."""

    def __init__(self, dims: int = 512):
        self.dims = dims
        self.name = f"hashing-{dims}"

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.dims
        words = tokenize(text)
        feats = words + [f"#{w[i:i + 3]}" for w in words for i in range(max(1, len(w) - 2))]
        for f in feats:
            h = int.from_bytes(hashlib.md5(f.encode()).digest()[:8], "little")
            v[h % self.dims] += 1.0 if (h >> 63) & 1 else -1.0
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / n for x in v]

    def embed(self, texts: list[str], input_type: str | None = None) -> list[list[float]]:
        return [self._vec(t) for t in texts]


class HTTPEmbedder:
    """OpenAI-compatible (/embeddings), Ollama (/api/embed) or Gemini embeddings."""

    def __init__(self, cfg: EmbeddingConfig, transport=urllib_transport):
        self.cfg, self.transport = cfg, transport
        self.name = f"{cfg.backend}-{cfg.model}"

    def embed(self, texts: list[str], input_type: str | None = None) -> list[list[float]]:
        c = self.cfg
        key = os.environ.get(c.api_key_env or {"openai": "OPENAI_API_KEY", "gemini": "GEMINI_API_KEY"}.get(c.backend, ""), "")
        if c.backend == "openai":
            body: dict[str, Any] = {"model": c.model, "input": texts}
            if input_type:
                body["input_type"] = input_type
            data = self.transport((c.base_url or "https://api.openai.com/v1") + "/embeddings",
                                  {"authorization": f"Bearer {key}"}, body, 120)
            return [d["embedding"] for d in sorted(data["data"], key=lambda d: d["index"])]
        if c.backend == "ollama":
            data = self.transport((c.base_url or "http://localhost:11434") + "/api/embed", {},
                                  {"model": c.model, "input": texts}, 120)
            return data["embeddings"]
        if c.backend == "gemini":
            base = c.base_url or "https://generativelanguage.googleapis.com/v1beta"
            data = self.transport(f"{base}/models/{c.model}:batchEmbedContents", {"x-goog-api-key": key},
                                  {"requests": [{"model": f"models/{c.model}", "content": {"parts": [{"text": t}]}}
                                                for t in texts]}, 120)
            return [e["values"] for e in data["embeddings"]]
        raise LLMError(f"unknown embedding backend {c.backend!r}")


_EMBEDDER_FACTORY = None


def set_embedder_factory(factory) -> None:
    """Override how embedders are built (``factory(cfg) -> embedder``); ``None`` restores the default.

    Used by the evaluation harness to route embedding calls through its own transport (quota handling,
    request accounting) without threading an object through every Reader/Writer constructor."""
    global _EMBEDDER_FACTORY
    _EMBEDDER_FACTORY = factory


def make_embedder(cfg: EmbeddingConfig):
    if _EMBEDDER_FACTORY is not None:
        return _EMBEDDER_FACTORY(cfg)
    return HashingEmbedder(cfg.dims) if cfg.backend == "hashing" else HTTPEmbedder(cfg)


class CachedEmbedder:
    def __init__(self, inner, cache_file: Path | None, batch_size: int = 64):
        self.inner, self.cache_file, self.batch_size = inner, cache_file, max(1, batch_size)
        self.cache: dict[str, list[float]] = {}
        if cache_file and cache_file.exists():
            self.cache = json.loads(cache_file.read_text())

    def embed(self, texts: list[str], input_type: str | None = None) -> list[list[float]]:
        prefix = f"{input_type}\0" if input_type else ""
        keys = [hashlib.sha256((prefix + t).encode()).hexdigest()[:24] for t in texts]
        missing = list({k: t for k, t in zip(keys, texts) if k not in self.cache}.items())
        try:
            for i in range(0, len(missing), self.batch_size):
                chunk = missing[i:i + self.batch_size]
                for (k, _), v in zip(chunk, self.inner.embed([t for _, t in chunk], input_type)):
                    self.cache[k] = v
        finally:  # keep what was embedded before a failure (e.g. a quota error mid-way)
            if missing and self.cache_file:
                self.cache_file.parent.mkdir(parents=True, exist_ok=True)
                tmp = self.cache_file.with_suffix(".tmp")
                tmp.write_text(json.dumps(self.cache))
                os.replace(tmp, self.cache_file)
        return [self.cache[k] for k in keys]


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (na * nb)


# ------------------------------------------------------------------------ index

class SearchIndex:
    """Lazily (re)built when Topic or Source changes."""

    def __init__(self, root: Path, cfg: Config, cache_dir: Path | None = None):
        self.root, self.cfg = Path(root), cfg
        inner = make_embedder(cfg.embedding)
        emb_dir = Path(cfg.embedding.cache_dir) if cfg.embedding.cache_dir else (cache_dir / "emb" if cache_dir else None)
        cfile = emb_dir / f"{inner.name.replace('/', '_')}.json" if emb_dir else None
        self.embedder = CachedEmbedder(inner, cfile, cfg.embedding.batch_size)
        self._fp: str | None = None
        self.passages: list[Passage] = []
        self.bm25: BM25 | None = None
        self.vectors: list[list[float]] | None = None

    def _fingerprint(self) -> str:
        h = file_hashes(self.root, "topics")
        h["manifest"] = SourceStore(self.root).digest()
        return hashlib.sha256(json.dumps(h, sort_keys=True).encode()).hexdigest()

    def refresh(self) -> None:
        fp = self._fingerprint()
        if fp != self._fp:
            self.passages = build_corpus(self.root)
            self.bm25 = BM25([tokenize(p.index_text) for p in self.passages], self.cfg.search.bm25_k1,
                             self.cfg.search.bm25_b)
            self.vectors = None
            self._fp = fp

    def _filter(self, path_filter, date_range) -> list[int]:
        return [i for i, p in enumerate(self.passages)
                if path_matches(p.path, path_filter) and (not date_range or date_overlaps(p.dates, date_range))]

    def _rank(self, scores: dict[int, float], top_k: int | None) -> list[dict[str, Any]]:
        k = top_k or self.cfg.search.top_k
        best = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
        return [{"location": self.passages[i].location, "kind": self.passages[i].kind,
                 "path": self.passages[i].path, "line": self.passages[i].line, "id": self.passages[i].id,
                 "score": round(s, 4), "text": self.passages[i].text} for i, s in best]

    def bm25_search(self, query: str, path_filter: str | None = None, date_range=None, top_k: int | None = None):
        self.refresh()
        allowed = self._filter(path_filter, date_range)
        all_scores = self.bm25.scores(tokenize(query)) if self.bm25 else []
        return self._rank({i: all_scores[i] for i in allowed if all_scores[i] > 0}, top_k)

    def embedding_search(self, query: str, path_filter: str | None = None, date_range=None, top_k: int | None = None):
        self.refresh()
        if self.vectors is None:
            self.vectors = (self.embedder.embed([p.index_text for p in self.passages],
                                                self.cfg.embedding.input_type_passage) if self.passages else [])
        allowed = self._filter(path_filter, date_range)
        q = self.embedder.embed([query], self.cfg.embedding.input_type_query)[0]
        return self._rank({i: cosine(q, self.vectors[i]) for i in allowed}, top_k)

    def hybrid_search(self, query: str, path_filter=None, date_range=None, top_k=None, k_rrf: int = 60):
        """Reciprocal-rank fusion of BM25 and dense rankings."""
        n = (top_k or self.cfg.search.top_k) * 3
        fused: dict[str, float] = {}
        rows: dict[str, dict] = {}
        for results in (self.bm25_search(query, path_filter, date_range, n),
                        self.embedding_search(query, path_filter, date_range, n)):
            for rank, r in enumerate(results):
                fused[r["location"]] = fused.get(r["location"], 0.0) + 1.0 / (k_rrf + rank + 1)
                rows[r["location"]] = r
        best = sorted(fused, key=lambda loc: (-fused[loc], loc))[: top_k or self.cfg.search.top_k]
        return [{**rows[loc], "score": round(fused[loc], 5)} for loc in best]
