"""Configuration: dataclass defaults, overridable from ``<workspace>/somem.toml``.

Every default chosen where the paper/spec is silent lives here (see PLAN.md).
"""
from __future__ import annotations

import os
import tomllib
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any


@dataclass
class LLMConfig:
    provider: str = "anthropic"          # anthropic | openai | gemini | local | scripted
    model: str = "claude-sonnet-5-5"
    base_url: str | None = None          # e.g. http://localhost:11434/v1 for a local server
    api_key_env: str | None = None       # env var holding the key (provider default if None)
    temperature: float = 0.0
    max_tokens: int = 4096
    max_retries: int = 5
    timeout_s: float = 120.0
    cache: bool = True
    script_file: str | None = None       # scripted provider: JSON list of replies (offline demos/tests)


@dataclass
class WriterConfig:
    llm: LLMConfig = field(default_factory=LLMConfig)
    prompt: str = "writer_v1"
    reorg_prompt: str = "writer_reorg_v1"
    repair_prompt: str = "writer_repair_v1"
    max_turns: int = 12
    max_retries: int = 3
    prefetch_k: int = 5


@dataclass
class ReaderConfig:
    llm: LLMConfig = field(default_factory=LLMConfig)
    prompt: str = "reader_v1"
    max_turns: int = 20
    recent_k: int = 20
    interface: str = "tools"             # tools | memory_search | shell


@dataclass
class ValidationConfig:
    auto_assign_ids: bool = True
    require_time: bool = False
    require_evidence: bool = True        # every paragraph needs >= 1 footnote
    allowed_precisions: list[str] = field(default_factory=lambda: ["year", "month", "day"])


@dataclass
class CoreConfig:
    max_tokens: int = 1500
    chars_per_token: int = 4


@dataclass
class ReorgConfig:
    every_n_sessions: int = 5            # 0 disables periodic reorganization


@dataclass
class ProbeConfig:
    enabled: bool = False
    question_prompt: str = "probe_question_v1"
    judge_prompt: str = "probe_judge_v1"


@dataclass
class SearchConfig:
    top_k: int = 8
    bm25_k1: float = 1.5
    bm25_b: float = 0.75


@dataclass
class EmbeddingConfig:
    backend: str = "hashing"             # hashing | openai | gemini | ollama
    model: str = ""
    base_url: str | None = None
    api_key_env: str | None = None
    dims: int = 512                      # hashing backend only
    # Asymmetric retrieval models (e.g. NVIDIA's embedqa family) need an input type per side; None = not sent.
    input_type_query: str | None = None
    input_type_passage: str | None = None
    batch_size: int = 64
    cache_dir: str | None = None         # default: <workspace>/.somem/cache/emb


@dataclass
class Config:
    seed: int = 0
    core_path: str = "topics/core.md"
    prompts_dir: str | None = None       # default: the prompts bundled in the package, or $SOMEM_PROMPTS_DIR
    writer: WriterConfig = field(default_factory=WriterConfig)
    reader: ReaderConfig = field(default_factory=ReaderConfig)
    validation: ValidationConfig = field(default_factory=ValidationConfig)
    core: CoreConfig = field(default_factory=CoreConfig)
    reorg: ReorgConfig = field(default_factory=ReorgConfig)
    probe: ProbeConfig = field(default_factory=ProbeConfig)
    search: SearchConfig = field(default_factory=SearchConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    # USD per million tokens: {"model-name": {"input": 3.0, "output": 15.0}}
    pricing: dict[str, dict[str, float]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _merge(obj: Any, data: dict[str, Any]) -> Any:
    names = {f.name: f for f in fields(obj)}
    for key, value in data.items():
        if key not in names:
            raise ValueError(f"unknown config key: {key}")
        current = getattr(obj, key)
        if is_dataclass(current) and isinstance(value, dict):
            _merge(current, value)
        else:
            setattr(obj, key, value)
    return obj


def load_config(workspace: Path | str | None = None, overrides: dict[str, Any] | None = None) -> Config:
    cfg = Config()
    if workspace is not None:
        path = Path(workspace) / "somem.toml"
        if path.exists():
            with path.open("rb") as fh:
                _merge(cfg, tomllib.load(fh))
    if overrides:
        _merge(cfg, overrides)
    return cfg


def prompts_dir(cfg: Config) -> Path:
    if cfg.prompts_dir:
        return Path(cfg.prompts_dir)
    env = os.environ.get("SOMEM_PROMPTS_DIR")
    if env:
        return Path(env)
    return Path(__file__).resolve().parent / "prompts"


DEFAULT_TOML = """\
# SoMem workspace configuration. Every key is optional; see opensomem/config.py for all defaults.
seed = 0
core_path = "topics/core.md"

[writer]
max_turns = 12
max_retries = 3

[writer.llm]
provider = "anthropic"          # anthropic | openai | gemini | local
model = "claude-sonnet-5-5"

[reader]
max_turns = 20
recent_k = 20
interface = "tools"             # tools | memory_search | shell

[reader.llm]
provider = "anthropic"
model = "claude-sonnet-5-5"

[core]
max_tokens = 1500

[reorg]
every_n_sessions = 5

[probe]
enabled = false

[embedding]
backend = "hashing"
"""
