"""Evaluation configuration (TOML). See ``eval/config.example.toml`` for every key."""
from __future__ import annotations

import hashlib
import json
import tomllib
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

from opensomem.config import Config, EmbeddingConfig, LLMConfig

from .transport import DEFAULT_DAILY_PATTERNS, DEFAULT_FATAL_PATTERNS, DEFAULT_TRANSIENT_PATTERNS

SYSTEMS = ("full_context", "bm25_rag", "dense_rag", "somem", "somem_no_topic")
PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"
PLACEHOLDER = "REPLACE_ME"
HARNESS_PROMPTS = ("locomo_judge.txt", "answer_v1.md", "citation_judge_v1.md")  # what the run fingerprint covers


@dataclass
class RunCfg:
    data: str = "eval/data/locomo10.json"
    conversations: list[str] = field(default_factory=lambda: ["conv-26"])
    categories: list[int] = field(default_factory=lambda: [1, 2, 3, 4])
    limit_per_category: int = 0          # 0 = every question; N = first N per category (file order)
    systems: list[str] = field(default_factory=lambda: list(SYSTEMS))
    cache_dir: str = "eval/cache"        # persistent LLM + embedding cache, shared across runs
    on_error: str = "stop"               # stop | record (non-quota failures on one question)
    seed: int = 0


@dataclass
class EndpointCfg:
    provider: str = "openai"
    base_url: str = "https://integrate.api.nvidia.com/v1"
    api_key_env: str = "NVIDIA_API_KEY"


@dataclass
class ModelCfg:
    model: str = ""
    provider: str | None = None          # default: [endpoint]
    base_url: str | None = None
    api_key_env: str | None = None
    temperature: float = 0.0
    max_tokens: int = 4096
    timeout_s: float = 180.0
    max_retries: int = 5


@dataclass
class EmbeddingCfg:
    backend: str = "openai"              # openai (any OpenAI-compatible /embeddings) | hashing (offline tests)
    model: str = "nvidia/nv-embedqa-e5-v5"
    base_url: str | None = None          # default: [endpoint]
    api_key_env: str | None = None
    input_type_query: str | None = "query"
    input_type_passage: str | None = "passage"
    batch_size: int = 16
    dims: int = 512                      # hashing only
    max_retries: int = 5


@dataclass
class RagCfg:
    top_k: int = 10                      # not specified for LoCoMo in the paper: our choice


@dataclass
class SoMemCfg:
    reorg_every_n_sessions: int = 5
    final_reorg: bool = False
    writer_max_turns: int = 12
    writer_max_retries: int = 3
    reader_max_turns: int = 20
    reader_interface: str = "tools"
    core_max_tokens: int = 1500


@dataclass
class QuotaCfg:
    daily_patterns: list[str] = field(default_factory=lambda: list(DEFAULT_DAILY_PATTERNS))
    transient_patterns: list[str] = field(default_factory=lambda: list(DEFAULT_TRANSIENT_PATTERNS))
    fatal_patterns: list[str] = field(default_factory=lambda: list(DEFAULT_FATAL_PATTERNS))
    max_retry_after_s: float = 600.0


@dataclass
class WriterMetricsCfg:
    citation_judge: bool = True
    citation_sample: int = 0             # 0 = judge every cited statement; N = fixed-seed sample of N
    core_dup_jaccard: float = 0.8


@dataclass
class ReportCfg:
    bootstrap_samples: int = 10000
    bootstrap_seed: int = 20261031       # the paper's seed
    ci: float = 0.95
    reference_system: str = "somem"


@dataclass
class EvalConfig:
    run: RunCfg = field(default_factory=RunCfg)
    endpoint: EndpointCfg = field(default_factory=EndpointCfg)
    writer: ModelCfg = field(default_factory=ModelCfg)
    reader: ModelCfg = field(default_factory=ModelCfg)
    judge: ModelCfg = field(default_factory=ModelCfg)
    embedding: EmbeddingCfg = field(default_factory=EmbeddingCfg)
    rag: RagCfg = field(default_factory=RagCfg)
    somem: SoMemCfg = field(default_factory=SoMemCfg)
    quota: QuotaCfg = field(default_factory=QuotaCfg)
    writer_metrics: WriterMetricsCfg = field(default_factory=WriterMetricsCfg)
    report: ReportCfg = field(default_factory=ReportCfg)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    # ------------------------------------------------------------ derived
    def llm(self, role: str) -> LLMConfig:
        m: ModelCfg = getattr(self, role)
        return LLMConfig(provider=m.provider or self.endpoint.provider, model=m.model,
                         base_url=m.base_url or self.endpoint.base_url,
                         api_key_env=m.api_key_env or self.endpoint.api_key_env, temperature=m.temperature,
                         max_tokens=m.max_tokens, max_retries=m.max_retries, timeout_s=m.timeout_s, cache=False)

    def embedding_config(self) -> EmbeddingConfig:
        e = self.embedding
        return EmbeddingConfig(backend=e.backend, model=e.model, base_url=e.base_url or self.endpoint.base_url,
                               api_key_env=e.api_key_env or self.endpoint.api_key_env, dims=e.dims,
                               input_type_query=e.input_type_query, input_type_passage=e.input_type_passage,
                               batch_size=e.batch_size, cache_dir=str(Path(self.run.cache_dir) / "emb"))

    def somem_config(self) -> Config:
        cfg = Config(seed=self.run.seed)
        cfg.writer.llm, cfg.reader.llm = self.llm("writer"), self.llm("reader")
        cfg.writer.max_turns, cfg.writer.max_retries = self.somem.writer_max_turns, self.somem.writer_max_retries
        cfg.reader.max_turns, cfg.reader.interface = self.somem.reader_max_turns, self.somem.reader_interface
        cfg.reorg.every_n_sessions = self.somem.reorg_every_n_sessions
        cfg.core.max_tokens = self.somem.core_max_tokens
        cfg.probe.enabled = False
        cfg.embedding = self.embedding_config()
        return cfg

    def fingerprint(self) -> str:
        """Hash of everything that changes answers or scores (not which/how many questions are run)."""
        d = self.to_dict()
        d.pop("run")
        d["seed"] = self.run.seed
        d.pop("report")
        d["prompts"] = {name: hashlib.sha256((PROMPTS_DIR / name).read_bytes()).hexdigest()
                        for name in HARNESS_PROMPTS}
        somem_prompts = Path(__file__).resolve().parent.parent / "opensomem" / "prompts"
        d["somem_prompts"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in sorted(somem_prompts.glob("*.md"))}
        return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:16]

    def validate(self) -> list[str]:
        errs = []
        for s in self.run.systems:
            if s not in SYSTEMS:
                errs.append(f"unknown system {s!r} (choose from {', '.join(SYSTEMS)})")
        needs = {"reader"}
        if "somem" in self.run.systems:
            needs.add("writer")
        needs.add("judge")
        for role in sorted(needs):
            if not getattr(self, role).model or getattr(self, role).model == PLACEHOLDER:
                errs.append(f"[{role}] model is not set")
        if self.run.on_error not in ("stop", "record"):
            errs.append("run.on_error must be 'stop' or 'record'")
        if not 1 <= len(self.run.conversations):
            errs.append("run.conversations is empty")
        if any(c not in (1, 2, 3, 4, 5) for c in self.run.categories):
            errs.append("run.categories must be within 1-5")
        if self.report.reference_system not in SYSTEMS:
            errs.append("report.reference_system is not a known system")
        return errs


def _merge(obj: Any, data: dict[str, Any], where: str = "") -> None:
    names = {f.name for f in fields(obj)}
    for k, v in data.items():
        if k not in names:
            raise ValueError(f"unknown config key {where}{k}")
        cur = getattr(obj, k)
        if is_dataclass(cur) and isinstance(v, dict):
            _merge(cur, v, f"{where}{k}.")
        else:
            setattr(obj, k, v)


def load_eval_config(path: Path | str | None = None, data: dict[str, Any] | None = None) -> EvalConfig:
    cfg = EvalConfig()
    if path is not None:
        with open(path, "rb") as fh:
            _merge(cfg, tomllib.load(fh))
    if data:
        _merge(cfg, data)
    return cfg


def config_from_dict(d: dict[str, Any]) -> EvalConfig:
    return load_eval_config(data=d)
