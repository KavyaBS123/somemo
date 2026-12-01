"""Edit proposals: the Writer's only way to change memory.

A proposal is a JSON list of operations applied to a *staged* copy::

    {"op": "create_file",      "path": "topics/x.md", "content": "..."}
    {"op": "write_file",       "path": "topics/x.md", "content": "..."}
    {"op": "delete_file",      "path": "topics/x.md"}
    {"op": "move_file",        "from": "topics/a.md", "to": "topics/b/a.md"}
    {"op": "upsert_paragraph", "path": "topics/x.md", "id": "4a8b10cd"?,  "text": "... [^a]",
                               "footnotes": {"a": "Time: 2026-03; Sources: D1:1"},
                               "after_heading": "Events"? | "after_id": "..."?}
    {"op": "delete_paragraph", "id": "4a8b10cd"}
    {"op": "move_paragraph",   "id": "4a8b10cd", "to": "topics/y.md", "after_heading"?: ...}
    {"op": "merge_paragraphs", "ids": ["a...", "b..."], "text": "...", "footnotes": {...}}
    {"op": "rename_heading",   "path": "topics/x.md", "old": "Events", "new": "Meetings"}

After application the runtime assigns missing IDs (if enabled), normalizes
footnotes, and repairs links broken by moves/merges.
"""
from __future__ import annotations

import itertools
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .markdown import (FOOTNOTE_MARK_RE, Block, FootnoteDef, TopicDoc, format_evidence, iter_links,
                       new_id, normalize, parse_topic, relative_link, resolve_link_path)
from .paths import UnsafePathError, check_rel_path, resolve_inside
from .workspace import load_topics

# Also matches an anchor glued to a footnote marker ("...[^e6]^73edf740"), as seen from a live model.
_TRAILING_ANCHORS_RE = re.compile(r"(?:[ \t]*\^[0-9a-f]{8})+[ \t]*$")


def _strip_anchors(text: str) -> tuple[str, str | None]:
    """Remove block anchors the model copied into paragraph text (the runtime appends the ID itself).

    Returns (clean text, last stripped ID or None)."""
    text = text.strip()
    m = _TRAILING_ANCHORS_RE.search(text)
    if not m:
        return text, None
    return text[: m.start()].rstrip(), m.group(0).split()[-1].lstrip("^")

OPS = {"create_file", "write_file", "delete_file", "move_file", "upsert_paragraph",
       "delete_paragraph", "move_paragraph", "merge_paragraphs", "rename_heading"}


@dataclass
class ApplyResult:
    errors: list[tuple[str, str]] = field(default_factory=list)   # (rule, message)
    touched: list[str] = field(default_factory=list)
    aliases: dict[str, str] = field(default_factory=dict)          # merged-away id -> kept id
    assigned_ids: list[str] = field(default_factory=list)


class _Applier:
    def __init__(self, root: Path, core_path: str, seed: int, salt: str):
        self.root = root
        self.core_path = core_path
        self.docs: dict[str, TopicDoc] = load_topics(root)
        self.deleted: set[str] = set()
        self.res = ApplyResult()
        self.seed, self.salt = seed, salt
        self._fn_counter = itertools.count(1)

    # -------------------------------------------------------------- helpers
    def path(self, value: Any) -> str:
        p = check_rel_path(value, prefix="topics/", suffix=".md")
        resolve_inside(self.root, p)  # symlink escape check
        self.res.touched.append(p)
        return p

    def locate(self, pid: str) -> tuple[str, int]:
        for path, doc in self.docs.items():
            i = doc.find(pid)
            if i is not None:
                return path, i
        raise KeyError(f"paragraph ^{pid} not found")

    def doc(self, path: str, create: bool = True) -> TopicDoc:
        if path not in self.docs:
            if not create:
                raise KeyError(f"file {path} does not exist")
            title = Path(path).stem.replace("_", " ").replace("-", " ").title()
            self.docs[path] = TopicDoc(path=path, blocks=[Block("heading", f"# {title}")])
            self.deleted.discard(path)
        return self.docs[path]

    def footnotes_in(self, doc: TopicDoc, raw: Any, text: str) -> str:
        """Install op-supplied footnotes under fresh labels; rewrite markers in ``text``."""
        if not raw:
            return text
        if not isinstance(raw, dict):
            raise ValueError("footnotes must be an object {label: definition}")
        mapping = {}
        for label, value in raw.items():
            if isinstance(value, dict):
                srcs = value.get("sources", [])
                if isinstance(srcs, str):
                    srcs = [s.strip() for s in srcs.split(",") if s.strip()]
                body = format_evidence(value.get("time"), list(srcs))
            else:
                body = str(value)
            fresh = f"n{next(self._fn_counter)}x{label}"
            while fresh in doc.footnotes:
                fresh = f"n{next(self._fn_counter)}x{label}"
            doc.footnotes[fresh] = FootnoteDef(fresh, body)
            mapping[str(label)] = fresh
        return FOOTNOTE_MARK_RE.sub(lambda m: f"[^{mapping.get(m.group(1), m.group(1))}]", text)

    def carry_footnotes(self, src: TopicDoc, dst: TopicDoc, text: str) -> str:
        """Copy the footnotes referenced by ``text`` from ``src`` into ``dst``."""
        raw = {m.group(1): src.footnotes[m.group(1)].body
               for m in FOOTNOTE_MARK_RE.finditer(text) if m.group(1) in src.footnotes}
        return self.footnotes_in(dst, raw, text)

    @staticmethod
    def insert_index(doc: TopicDoc, op: dict) -> int:
        if op.get("after_id"):
            i = doc.find(str(op["after_id"]))
            if i is None:
                raise KeyError(f"after_id ^{op['after_id']} not found in {doc.path}")
            return i + 1
        if op.get("after_heading"):
            want = str(op["after_heading"]).lstrip("#").strip().lower()
            for i, b in enumerate(doc.blocks):
                if b.kind == "heading" and b.text.lstrip("#").strip().lower() == want:
                    lvl = b.heading_level
                    j = i + 1
                    while j < len(doc.blocks) and not (doc.blocks[j].kind == "heading"
                                                       and doc.blocks[j].heading_level <= lvl):
                        j += 1
                    return j
            raise KeyError(f"heading {op['after_heading']!r} not found in {doc.path}")
        return len(doc.blocks)

    # ------------------------------------------------------------------ ops
    def op_create_file(self, op):
        p = self.path(op.get("path"))
        if p in self.docs:
            raise ValueError(f"{p} already exists (use write_file to overwrite)")
        self.op_write_file(op)

    def op_write_file(self, op):
        p = self.path(op.get("path"))
        content = op.get("content")
        if not isinstance(content, str):
            raise ValueError("content must be a string")
        self.docs[p] = parse_topic(content, p)
        self.deleted.discard(p)

    def op_delete_file(self, op):
        p = self.path(op.get("path"))
        if p not in self.docs:
            raise KeyError(f"{p} does not exist")
        del self.docs[p]
        self.deleted.add(p)

    def op_move_file(self, op):
        src, dst = self.path(op.get("from")), self.path(op.get("to"))
        if src not in self.docs:
            raise KeyError(f"{src} does not exist")
        if dst in self.docs:
            raise ValueError(f"{dst} already exists")
        doc = self.docs.pop(src)
        doc.path = dst
        self.docs[dst] = doc
        self.deleted.add(src)

    def op_upsert_paragraph(self, op):
        text = op.get("text")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must be a non-empty string")
        text, embedded = _strip_anchors(text)
        pid = op.get("id") or embedded
        pid = str(pid).lstrip("^") if pid else None
        target = self.path(op["path"]) if op.get("path") else None
        if pid:
            try:
                cur_path, idx = self.locate(pid)
            except KeyError:
                cur_path, idx = None, None
        else:
            cur_path, idx = None, None
        if cur_path is not None and (target is None or target == cur_path):
            doc = self.docs[cur_path]
            doc.blocks[idx].text = self.footnotes_in(doc, op.get("footnotes"), text)
            return
        if target is None:
            raise ValueError("path is required when creating a new paragraph")
        if cur_path is not None:  # exists elsewhere: move + replace
            self.docs[cur_path].blocks.pop(idx)
        doc = self.doc(target)
        block = Block("para", self.footnotes_in(doc, op.get("footnotes"), text), pid=pid)
        doc.blocks.insert(self.insert_index(doc, op), block)

    def op_delete_paragraph(self, op):
        path, idx = self.locate(str(op.get("id", "")).lstrip("^"))
        self.docs[path].blocks.pop(idx)

    def op_move_paragraph(self, op):
        pid = str(op.get("id", "")).lstrip("^")
        src_path, idx = self.locate(pid)
        dst_path = self.path(op.get("to"))
        src = self.docs[src_path]
        block = src.blocks.pop(idx)
        dst = self.doc(dst_path)
        if dst is not src:
            block.text = self.carry_footnotes(src, dst, block.text)
        dst.blocks.insert(self.insert_index(dst, op), block)

    def op_merge_paragraphs(self, op):
        ids = [str(i).lstrip("^") for i in op.get("ids") or []]
        if len(ids) < 2:
            raise ValueError("merge_paragraphs needs at least two ids")
        keep = ids[0]
        keep_path, keep_idx = self.locate(keep)
        for other in ids[1:]:
            self.locate(other)  # existence check before mutating
        text = op.get("text")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must be a non-empty string")
        # Make every merged paragraph's footnotes available in the kept file.
        keep_doc = self.docs[keep_path]
        for other in ids[1:]:
            opath, oidx = self.locate(other)
            odoc = self.docs[opath]
            if odoc is not keep_doc:
                for m in FOOTNOTE_MARK_RE.finditer(odoc.blocks[oidx].text):
                    lab = m.group(1)
                    if lab in odoc.footnotes and lab not in keep_doc.footnotes:
                        keep_doc.footnotes[lab] = FootnoteDef(lab, odoc.footnotes[lab].body)
            odoc.blocks.pop(oidx)
            self.res.aliases[other] = keep
        keep_path, keep_idx = self.locate(keep)
        keep_doc.blocks[keep_idx].text = self.footnotes_in(keep_doc, op.get("footnotes"), _strip_anchors(text)[0])
        if op.get("path"):
            self.op_move_paragraph({"id": keep, "to": op["path"], "after_heading": op.get("after_heading")})

    def op_rename_heading(self, op):
        doc = self.doc(self.path(op.get("path")), create=False)
        old = str(op.get("old", "")).lstrip("#").strip().lower()
        for b in doc.blocks:
            if b.kind == "heading" and b.text.lstrip("#").strip().lower() == old:
                b.text = "#" * b.heading_level + " " + str(op.get("new", "")).strip()
                return
        raise KeyError(f"heading {op.get('old')!r} not found in {doc.path}")

    # -------------------------------------------------------------- finalize
    def finalize(self, auto_assign_ids: bool) -> None:
        existing = {b.pid for d in self.docs.values() for b in d.paragraphs() if b.pid}
        for path in sorted(self.docs):
            doc = self.docs[path]
            for n, b in enumerate(doc.blocks):
                if b.kind == "para" and not b.pid and not b.bad_id and auto_assign_ids:
                    b.pid = new_id(existing, self.seed, f"{self.salt}:{path}:{n}:{b.text}")
                    self.res.assigned_ids.append(b.pid)
            normalize(doc)
        self.repair_links()

    def repair_links(self) -> None:
        where = {b.pid: p for p, d in self.docs.items() for b in d.paragraphs() if b.pid}
        for path, doc in self.docs.items():
            for b in doc.paragraphs():
                def fix(m: re.Match) -> str:
                    label, lpath, pid = m.group(1), m.group(2), m.group(3)
                    pid = self.res.aliases.get(pid, pid)
                    if pid in where:
                        lpath = relative_link(path, where[pid])
                    return f"[{label}]({lpath}#^{pid})"
                b.text = re.sub(r"(?<!!)\[([^\]\n]*)\]\(([^)\s#]*)#\^([^)\s]+)\)", fix, b.text)

    def write(self) -> None:
        tdir = self.root / "topics"
        for p in sorted(self.deleted):
            if p not in self.docs:
                f = self.root / p
                if f.exists():
                    f.unlink()
        for path, doc in self.docs.items():
            f = resolve_inside(self.root, path)
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(doc.render(), encoding="utf-8")
        # Remove directories emptied by moves/deletes.
        for d in sorted((p for p in tdir.rglob("*") if p.is_dir()), key=lambda p: -len(p.parts)):
            if not any(d.iterdir()):
                d.rmdir()


def apply_edits(root: Path, edits: Any, *, core_path: str, seed: int, salt: str,
                auto_assign_ids: bool = True) -> ApplyResult:
    """Apply a proposal to the staged workspace at ``root``.

    Errors are collected per op as ``(rule, message)``; an op that fails is
    skipped (the proposal will be rejected by the caller anyway).
    """
    ap = _Applier(Path(root), core_path, seed, salt)
    if isinstance(edits, dict) and "edits" in edits:
        edits = edits["edits"]
    if not isinstance(edits, list):
        ap.res.errors.append(("proposal", "edits must be a JSON list of operations"))
        return ap.res
    for n, op in enumerate(edits, start=1):
        if not isinstance(op, dict) or op.get("op") not in OPS:
            ap.res.errors.append(("proposal", f"edit #{n}: unknown or missing op {op.get('op') if isinstance(op, dict) else op!r}"))
            continue
        try:
            getattr(ap, f"op_{op['op']}")(op)
        except UnsafePathError as exc:
            ap.res.errors.append(("paths", f"edit #{n} ({op['op']}): {exc}"))
        except (KeyError, ValueError, TypeError) as exc:
            msg = exc.args[0] if exc.args else str(exc)
            ap.res.errors.append(("proposal", f"edit #{n} ({op['op']}): {msg}"))
    ap.finalize(auto_assign_ids)
    ap.write()
    return ap.res


def normalize_workspace(root: Path, *, core_path: str, seed: int, auto_assign_ids: bool = True) -> ApplyResult:
    """Normalize + repair every Topic file without applying any edit."""
    return apply_edits(root, [], core_path=core_path, seed=seed, salt="normalize",
                       auto_assign_ids=auto_assign_ids)
