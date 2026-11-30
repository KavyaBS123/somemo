"""Runtime validation of a staged workspace. A proposal is accepted only if
every rule passes.

Rules (codes used in errors and logs):

* ``source_unchanged``   Source bytes/manifest identical to the live digest
* ``source_refs``        every footnote Source ID resolves to a Source record
* ``links``              every paragraph link resolves to an existing paragraph ID
* ``paragraph_contract`` unique 8-hex IDs on every paragraph; footnotes well-formed
* ``time``               time values valid and at an allowed precision
* ``paths``              everything stays inside ``topics/`` (no traversal/absolute/symlinks)
* ``core``               Core exists, its references resolve, and it fits its capacity
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

from .config import Config
from .markdown import FOOTNOTE_MARK_RE, HEX8_RE, SOURCE_ID_RE, iter_links, parse_evidence, \
    resolve_link_path, time_precision
from .paths import UnsafePathError, check_rel_path
from .source import SourceStore
from .workspace import load_topics

RULES = ("source_unchanged", "source_refs", "links", "paragraph_contract", "time", "paths", "core")


@dataclass(frozen=True)
class ValidationError:
    rule: str
    message: str
    path: str = ""
    line: int = 0

    def __str__(self) -> str:
        loc = f"{self.path}:{self.line}: " if self.path and self.line else (f"{self.path}: " if self.path else "")
        return f"[{self.rule}] {loc}{self.message}"


def approx_tokens(text: str, chars_per_token: int) -> int:
    return math.ceil(len(text) / max(1, chars_per_token))


def validate(root: Path, cfg: Config, *, live_source: SourceStore, source_digest: str,
             touched_paths: list[str] | None = None) -> list[ValidationError]:
    root = Path(root)
    errs: list[ValidationError] = []
    add = lambda rule, msg, path="", line=0: errs.append(ValidationError(rule, msg, path, line))

    # -- source_unchanged ----------------------------------------------------
    for problem in live_source.verify(root=root, expected_digest=source_digest):
        add("source_unchanged", problem)
    staged_source = SourceStore(root)
    try:
        records = staged_source.records()
    except Exception:  # manifest unreadable — already reported above
        records = {}
    if set(records) != set(live_source.records()):
        add("source_unchanged", "Source record set differs from the live archive")

    # -- paths ----------------------------------------------------------------
    for p in touched_paths or []:
        try:
            check_rel_path(p, prefix="topics/", suffix=".md")
        except UnsafePathError as exc:
            add("paths", str(exc))
    tdir = root / "topics"
    root_r = root.resolve()
    for p in sorted(tdir.rglob("*")) if tdir.exists() else []:
        rel = p.relative_to(root).as_posix()
        if p.is_symlink():
            add("paths", "symlinks are not allowed in topics/", rel)
            continue
        if root_r not in p.resolve().parents:
            add("paths", "file resolves outside the workspace", rel)
        if p.is_file() and p.suffix != ".md":
            add("paths", "only .md files are allowed in topics/", rel)
        if any(part.startswith(".") for part in Path(rel).parts):
            add("paths", "hidden files are not allowed in topics/", rel)

    docs = load_topics(root)

    # -- paragraph_contract ---------------------------------------------------
    seen: dict[str, str] = {}
    for path, doc in docs.items():
        for e in doc.errors:
            add("paragraph_contract", e, path)
        referenced: set[str] = set()
        for b in doc.paragraphs():
            if b.bad_id is not None:
                add("paragraph_contract", f"malformed paragraph ID ^{b.bad_id} (need 8 lowercase hex chars)", path, b.line)
            elif not b.pid:
                add("paragraph_contract", "paragraph has no trailing ^ID", path, b.line)
            elif not HEX8_RE.match(b.pid):
                add("paragraph_contract", f"malformed paragraph ID ^{b.pid}", path, b.line)
            elif b.pid in seen:
                add("paragraph_contract", f"duplicate paragraph ID ^{b.pid} (also in {seen[b.pid]})", path, b.line)
            else:
                seen[b.pid] = path
            markers = [m.group(1) for m in FOOTNOTE_MARK_RE.finditer(b.text)]
            if not markers and cfg.validation.require_evidence:
                add("paragraph_contract", "paragraph has no evidence footnote", path, b.line)
            for label in markers:
                referenced.add(label)
                if label not in doc.footnotes:
                    add("paragraph_contract", f"footnote [^{label}] has no definition", path, b.line)
        for label, fn in doc.footnotes.items():
            ev = parse_evidence(fn.body)
            for e in ev.errors:
                add("paragraph_contract", f"footnote [^{label}]: {e}", path, fn.line)
            if label not in referenced:
                add("paragraph_contract", f"footnote [^{label}] is defined but never used", path, fn.line)

            # -- time -----------------------------------------------------------
            if ev.time is None:
                if cfg.validation.require_time:
                    add("time", f"footnote [^{label}] has no Time", path, fn.line)
            else:
                prec = time_precision(ev.time)
                if prec is None:
                    add("time", f"footnote [^{label}]: invalid time {ev.time!r} (use YYYY, YYYY-MM or YYYY-MM-DD)", path, fn.line)
                elif prec not in cfg.validation.allowed_precisions:
                    add("time", f"footnote [^{label}]: precision {prec!r} not allowed", path, fn.line)

            # -- source_refs ----------------------------------------------------
            for sid in ev.sources:
                if not SOURCE_ID_RE.match(sid):
                    add("source_refs", f"footnote [^{label}]: malformed Source ID {sid!r}", path, fn.line)
                elif sid not in records:
                    add("source_refs", f"footnote [^{label}]: Source {sid} does not exist", path, fn.line)

    # -- links ----------------------------------------------------------------
    for path, doc in docs.items():
        for b in doc.paragraphs():
            for _, label, lpath, pid in iter_links(b.text):
                target = resolve_link_path(path, lpath)
                if pid not in seen:
                    add("links", f"link [{label}]({lpath}#^{pid}) points to unknown paragraph", path, b.line)
                elif seen[pid] != target:
                    add("links", f"link [{label}]({lpath}#^{pid}) points to {target} but ^{pid} is in {seen[pid]}", path, b.line)

    # -- core -----------------------------------------------------------------
    core = docs.get(cfg.core_path)
    if core is None:
        add("core", f"Core file {cfg.core_path} is missing")
    else:
        text = (root / cfg.core_path).read_text(encoding="utf-8")
        tokens = approx_tokens(text, cfg.core.chars_per_token)
        if tokens > cfg.core.max_tokens:
            add("core", f"Core is ~{tokens} tokens, over capacity {cfg.core.max_tokens}; "
                        "move detail to Topic files and keep only the essentials", cfg.core_path)
        core_errors = [e for e in errs if e.path == cfg.core_path and e.rule in ("links", "source_refs")]
        if core_errors:
            add("core", f"Core has {len(core_errors)} unresolved reference(s)", cfg.core_path)
    return errs
