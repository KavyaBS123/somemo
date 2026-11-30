"""Topic Markdown format: parsing, serialization, normalization.

A Topic file is a sequence of blocks separated by blank lines. Block kinds:

* ``heading``  – a line starting with ``#``
* ``para``     – a memory unit; must end with `` ^<8 hex>`` (its stable ID)
* ``comment``  – an HTML comment block (ignored by views)

Footnote definitions (``[^e1]: Time: 2026-05; Sources: D1:1``) are collected
from anywhere in the file and re-emitted at the end on serialization.
"""
from __future__ import annotations

import calendar
import hashlib
import posixpath
import re
from dataclasses import dataclass, field

PARA_ID_RE = re.compile(r"[ \t]\^([0-9a-f]{8})[ \t]*$")
TRAILING_CARET_RE = re.compile(r"[ \t]\^(\S+)[ \t]*$")
FOOTNOTE_MARK_RE = re.compile(r"\[\^([^\]\s]+)\](?!:)")
FOOTNOTE_DEF_RE = re.compile(r"^\[\^([^\]\s]+)\]:[ \t]*(.*)$")
# [text](path.md#^id) or [text](#^id); image links excluded.
LINK_RE = re.compile(r"(?<!!)\[([^\]\n]*)\]\(([^)\s#]*)#\^([^)\s]+)\)")
HEADING_RE = re.compile(r"^#{1,6}\s+\S")
SOURCE_ID_RE = re.compile(r"^D\d+:\d+$")
TIME_RE = re.compile(r"^(\d{4})(?:-(\d{2})(?:-(\d{2}))?)?$")
HEX8_RE = re.compile(r"^[0-9a-f]{8}$")
FENCE_RE = re.compile(r"^(`{3,}|~{3,})")


# --------------------------------------------------------------------------- time

def time_precision(value: str) -> str | None:
    """Return 'year' | 'month' | 'day' for a valid time string, else None."""
    m = TIME_RE.match(value.strip())
    if not m:
        return None
    year, month, day = m.group(1), m.group(2), m.group(3)
    if int(year) < 1:
        return None
    if month is None:
        return "year"
    if not 1 <= int(month) <= 12:
        return None
    if day is None:
        return "month"
    if not 1 <= int(day) <= calendar.monthrange(int(year), int(month))[1]:
        return None
    return "day"


# ------------------------------------------------------------------------ evidence

@dataclass
class Evidence:
    time: str | None
    sources: list[str]
    errors: list[str] = field(default_factory=list)


def parse_evidence(body: str) -> Evidence:
    """Parse ``Time: 2026-05; Sources: D1:1, D2:3``."""
    time: str | None = None
    sources: list[str] = []
    errors: list[str] = []
    seen_sources = False
    for part in [p.strip() for p in body.split(";") if p.strip()]:
        if ":" not in part:
            errors.append(f"malformed evidence field {part!r} (expected 'Key: value')")
            continue
        key, value = part.split(":", 1)
        key, value = key.strip().lower(), value.strip()
        if key == "time":
            if time is not None:
                errors.append("duplicate Time field")
            time = value
        elif key == "sources":
            seen_sources = True
            sources = [s.strip() for s in value.split(",") if s.strip()]
        else:
            errors.append(f"unknown evidence field {key!r}")
    if not seen_sources or not sources:
        errors.append("evidence must list at least one Source ID")
    return Evidence(time=time, sources=sources, errors=errors)


def format_evidence(time: str | None, sources: list[str]) -> str:
    parts = []
    if time:
        parts.append(f"Time: {time}")
    parts.append("Sources: " + ", ".join(sources))
    return "; ".join(parts)


# -------------------------------------------------------------------------- blocks

@dataclass
class Block:
    kind: str                 # heading | para | comment
    text: str                 # para: body without trailing ID
    pid: str | None = None
    line: int = 0             # 1-based start line in the parsed file
    bad_id: str | None = None # trailing ^token that is not 8 lowercase hex chars

    def render(self) -> str:
        if self.kind == "para" and self.pid:
            return f"{self.text} ^{self.pid}"
        if self.kind == "para" and self.bad_id:
            return f"{self.text} ^{self.bad_id}"
        return self.text

    @property
    def heading_level(self) -> int:
        return len(self.text) - len(self.text.lstrip("#")) if self.kind == "heading" else 0


@dataclass
class FootnoteDef:
    label: str
    body: str
    line: int = 0


@dataclass
class TopicDoc:
    path: str                                  # workspace-relative, e.g. topics/events.md
    blocks: list[Block] = field(default_factory=list)
    footnotes: dict[str, FootnoteDef] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)   # parse-level problems

    # -- queries -----------------------------------------------------------
    def paragraphs(self) -> list[Block]:
        return [b for b in self.blocks if b.kind == "para"]

    def find(self, pid: str) -> int | None:
        for i, b in enumerate(self.blocks):
            if b.kind == "para" and b.pid == pid:
                return i
        return None

    def heading_path(self, index: int) -> list[str]:
        """Headings enclosing block ``index`` (outermost first)."""
        stack: list[tuple[int, str]] = []
        for b in self.blocks[:index]:
            if b.kind == "heading":
                lvl = b.heading_level
                stack = [s for s in stack if s[0] < lvl]
                stack.append((lvl, b.text.lstrip("#").strip()))
        return [s[1] for s in stack]

    def evidence_for(self, block: Block) -> list[tuple[str, str, Evidence | None]]:
        """[(label, statement, evidence)] for each footnote marker in a paragraph."""
        out = []
        for label, statement in statements(block.text):
            fn = self.footnotes.get(label)
            out.append((label, statement, parse_evidence(fn.body) if fn else None))
        return out

    # -- serialization -----------------------------------------------------
    def render(self) -> str:
        parts = [b.render() for b in self.blocks]
        if self.footnotes:
            parts.append("\n".join(f"[^{f.label}]: {f.body}" for f in self.footnotes.values()))
        text = "\n\n".join(p.strip("\n") for p in parts if p.strip())
        return text + "\n" if text else ""


def _split_blocks(text: str) -> list[tuple[int, list[str]]]:
    """Split into (start_line, lines) blocks on blank lines; fences stay whole;
    a heading line is always its own block."""
    blocks: list[tuple[int, list[str]]] = []
    cur: list[str] = []
    start = 0
    fence: str | None = None

    def flush():
        nonlocal cur
        if cur:
            blocks.append((start, cur))
        cur = []

    for i, raw in enumerate(text.splitlines(), start=1):
        line = raw.rstrip()
        if fence:
            cur.append(line)
            if line.startswith(fence):
                fence = None
            continue
        m = FENCE_RE.match(line)
        if m:
            if not cur:
                start = i
            cur.append(line)
            fence = m.group(1)
            continue
        if not line.strip():
            flush()
            continue
        if HEADING_RE.match(line):
            flush()
            blocks.append((i, [line]))
            continue
        if not cur:
            start = i
        cur.append(line)
    flush()
    return blocks


def parse_topic(text: str, path: str = "") -> TopicDoc:
    doc = TopicDoc(path=path)
    for start, lines in _split_blocks(text):
        # Pull footnote definitions out of any block.
        body_lines: list[str] = []
        body_start = None
        for offset, line in enumerate(lines):
            m = FOOTNOTE_DEF_RE.match(line)
            if m:
                label, body = m.group(1), m.group(2).strip()
                if label in doc.footnotes:
                    doc.errors.append(f"{path}:{start + offset}: duplicate footnote definition [^{label}]")
                else:
                    doc.footnotes[label] = FootnoteDef(label, body, start + offset)
            else:
                if body_start is None:
                    body_start = start + offset
                body_lines.append(line)
        if not body_lines:
            continue
        joined = "\n".join(body_lines)
        if len(body_lines) == 1 and HEADING_RE.match(joined):
            doc.blocks.append(Block("heading", joined, line=body_start or start))
            continue
        if joined.lstrip().startswith("<!--") and joined.rstrip().endswith("-->"):
            doc.blocks.append(Block("comment", joined, line=body_start or start))
            continue
        m = PARA_ID_RE.search(joined)
        if m:
            doc.blocks.append(Block("para", joined[: m.start()].rstrip(), pid=m.group(1), line=body_start or start))
            continue
        m = TRAILING_CARET_RE.search(joined)
        if m and not joined.rstrip().endswith("]"):
            doc.blocks.append(Block("para", joined[: m.start()].rstrip(), bad_id=m.group(1), line=body_start or start))
            continue
        doc.blocks.append(Block("para", joined, line=body_start or start))
    return doc


# ---------------------------------------------------------------------- statements

def strip_links(text: str) -> str:
    text = LINK_RE.sub(lambda m: m.group(1), text)
    return re.sub(r"(?<!!)\[([^\]\n]*)\]\([^)\s]*\)", r"\1", text)


def statements(text: str) -> list[tuple[str, str]]:
    """Split a paragraph at footnote markers.

    The statement for marker *i* is the text between the previous marker (or
    the paragraph start) and marker *i*. Consecutive markers share the
    preceding statement.
    """
    out: list[tuple[str, str]] = []
    last_end = 0
    last_statement = ""
    for m in FOOTNOTE_MARK_RE.finditer(text):
        segment = text[last_end : m.start()]
        segment = FOOTNOTE_MARK_RE.sub("", segment)
        segment = " ".join(strip_links(segment).split()).strip()
        if segment:
            last_statement = segment
        out.append((m.group(1), last_statement))
        last_end = m.end()
    return out


def plain_text(text: str) -> str:
    return " ".join(strip_links(FOOTNOTE_MARK_RE.sub("", text)).split())


# ---------------------------------------------------------------------- normalize

def normalize(doc: TopicDoc) -> TopicDoc:
    """Canonical form: footnotes renumbered e1..en in order of first use,
    unreferenced definitions dropped, defined labels only."""
    order: list[str] = []
    for b in doc.blocks:
        if b.kind != "para":
            continue
        for m in FOOTNOTE_MARK_RE.finditer(b.text):
            label = m.group(1)
            if label in doc.footnotes and label not in order:
                order.append(label)
    mapping = {old: f"e{i}" for i, old in enumerate(order, start=1)}
    # Two-phase rename to avoid collisions (e.g. e2 -> e1 while e1 -> e2).
    def rename(m: re.Match) -> str:
        return f"[^{mapping.get(m.group(1), m.group(1))}]"
    for b in doc.blocks:
        if b.kind == "para":
            b.text = FOOTNOTE_MARK_RE.sub(rename, b.text)
            b.text = "\n".join(line.rstrip() for line in b.text.splitlines())
    doc.footnotes = {
        mapping[old]: FootnoteDef(mapping[old], " ".join(doc.footnotes[old].body.split()))
        for old in order
    }
    return doc


# ----------------------------------------------------------------------------- ids

def new_id(existing: set[str], seed: int, salt: str) -> str:
    counter = 0
    while True:
        pid = hashlib.sha256(f"{seed}:{salt}:{counter}".encode()).hexdigest()[:8]
        if pid not in existing:
            existing.add(pid)
            return pid
        counter += 1


# --------------------------------------------------------------------------- links

def iter_links(text: str):
    """Yield (match, label, path, pid) for paragraph links."""
    for m in LINK_RE.finditer(text):
        yield m, m.group(1), m.group(2), m.group(3)


def resolve_link_path(src_path: str, link_path: str) -> str:
    """Resolve a link path relative to the source file (workspace-relative)."""
    if not link_path:
        return src_path
    return posixpath.normpath(posixpath.join(posixpath.dirname(src_path), link_path))


def relative_link(src_path: str, target_path: str) -> str:
    if src_path == target_path:
        return ""
    return posixpath.relpath(target_path, posixpath.dirname(src_path) or ".")
