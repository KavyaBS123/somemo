"""Read-only tools for the Writer and Reader. Nothing here can write.

Read-only is enforced in code: files are only ever opened for reading, every
path is confined to the workspace's memory directories, and the optional
shell interface runs an allow-listed command set without a shell.
"""
from __future__ import annotations

import re
import shlex
import shutil
import subprocess
from pathlib import Path
from typing import Any

from .agent import Tool
from .config import Config
from .paths import UnsafePathError, check_rel_path, resolve_inside
from .search import SearchIndex

READABLE_DIRS = ("source", "topics", "timeline", "views")


class ReadOnlyTools:
    def __init__(self, root: Path, cfg: Config, cache_dir: Path | None = None):
        self.root = Path(root).resolve()
        self.cfg = cfg
        self.index = SearchIndex(self.root, cfg, cache_dir)

    # ------------------------------------------------------------------ paths
    def _path(self, path: str | None) -> tuple[str, Path]:
        if path in (None, "", ".", "/"):
            return ".", self.root
        rel = check_rel_path(str(path).rstrip("/"))
        if rel.split("/")[0] not in READABLE_DIRS:
            raise UnsafePathError(f"{path!r} is outside memory (readable: {', '.join(READABLE_DIRS)})")
        return rel, resolve_inside(self.root, rel)

    # ------------------------------------------------------------------ tools
    def list_memory_files(self, path: str | None = None) -> str:
        rel, p = self._path(path)
        if not p.exists():
            return f"Error: {rel} does not exist"
        if p.is_file():
            return rel
        bases = [self.root / d for d in READABLE_DIRS] if rel == "." else [p]
        lines = []
        for base in bases:
            if not base.exists():
                continue
            for f in sorted(base.rglob("*")):
                if f.is_file() and not f.name.startswith("."):
                    n = sum(1 for _ in f.open("r", encoding="utf-8", errors="replace"))
                    lines.append(f"{f.relative_to(self.root).as_posix()}  ({n} lines)")
        return "\n".join(lines) or "(empty)"

    def read_memory_file(self, path: str, offset: int = 1, limit: int = 200) -> str:
        rel, p = self._path(path)
        if not p.is_file():
            return f"Error: {rel} is not a file"
        offset, limit = max(1, int(offset)), max(1, min(int(limit), 1000))
        with p.open("r", encoding="utf-8", errors="replace") as fh:
            lines = fh.read().splitlines()
        chunk = lines[offset - 1: offset - 1 + limit]
        body = "\n".join(f"{i:>5}\t{line}" for i, line in enumerate(chunk, start=offset))
        more = len(lines) - (offset - 1 + len(chunk))
        tail = f"\n… {more} more lines (use offset={offset + len(chunk)})" if more > 0 else ""
        return f"{rel} (lines {offset}-{offset + len(chunk) - 1} of {len(lines)})\n{body}{tail}"

    def bm25_search(self, query: str, path_filter: str | None = None, date_range: Any = None,
                    top_k: int | None = None) -> list[dict]:
        return self.index.bm25_search(query, path_filter, date_range, top_k)

    def embedding_search(self, query: str, path_filter: str | None = None, date_range: Any = None,
                         top_k: int | None = None) -> list[dict]:
        return self.index.embedding_search(query, path_filter, date_range, top_k)

    def memory_search(self, query: str, mode: str = "hybrid", path_filter: str | None = None,
                      date_range: Any = None, top_k: int | None = None) -> list[dict]:
        if mode == "bm25":
            return self.bm25_search(query, path_filter, date_range, top_k)
        if mode in ("dense", "embedding"):
            return self.embedding_search(query, path_filter, date_range, top_k)
        if mode == "hybrid":
            return self.index.hybrid_search(query, path_filter, date_range, top_k)
        raise ValueError("mode must be bm25, dense or hybrid")

    # ------------------------------------------------------------------ shell
    SHELL_ALLOWED = {"ls", "find", "rg", "grep", "cat", "sed", "head", "tail", "wc"}
    _FIND_BANNED = {"-exec", "-execdir", "-delete", "-ok", "-okdir", "-fprint", "-fprint0", "-fprintf", "-fls"}
    _RG_BANNED = {"--pre", "--pre-glob"}

    _SED_SCRIPT = re.compile(r"^(\d+|\$)(,(\d+|\$))?p$")

    def _check_argv(self, argv: list[str]) -> None:
        cmd = argv[0]
        if cmd not in self.SHELL_ALLOWED:
            raise UnsafePathError(f"command {cmd!r} not allowed (allowed: {', '.join(sorted(self.SHELL_ALLOWED))})")
        if cmd == "sed":
            # Only line-range printing: sed -n 'A,Bp' FILE...
            opts = [a for a in argv[1:] if a.startswith("-")]
            rest = [a for a in argv[1:] if not a.startswith("-")]
            if opts != ["-n"] or not rest or not self._SED_SCRIPT.match(rest[0]):
                raise UnsafePathError("only `sed -n 'START,ENDp' FILE` is allowed")
        for a in argv[1:]:
            if cmd == "sed" and (a.startswith("-i") or a.startswith("--in-place") or a in ("-s",)):
                raise UnsafePathError("sed in-place editing is not allowed")
            if cmd == "find" and a in self._FIND_BANNED:
                raise UnsafePathError(f"find {a} is not allowed")
            if cmd == "rg" and any(a.startswith(b) for b in self._RG_BANNED):
                raise UnsafePathError(f"rg {a} is not allowed")
            if a.startswith("-"):
                if "=" not in a:
                    continue
                a = a.split("=", 1)[1]
            # Anything that looks like a path must stay inside the workspace.
            parts = a.split("/")
            if a.startswith("/") or a.startswith("~") or ".." in parts:
                raise UnsafePathError(f"path {a!r} escapes the workspace")
            if any(p.startswith(".") and p not in (".",) for p in parts if p) and "/" in a:
                raise UnsafePathError(f"hidden path {a!r} is not readable")

    def shell(self, command: str) -> str:
        """Run an allow-listed, read-only command (pipes allowed; no redirects)."""
        if any(tok in command for tok in (">", "<", "`", "$(", ";", "&&", "||", "&")):
            return "Error: redirects, subshells and command chaining are not allowed (pipes are)"
        stages = [shlex.split(part) for part in command.split("|")]
        if any(not s for s in stages):
            return "Error: empty pipeline stage"
        try:
            for argv in stages:
                self._check_argv(argv)
        except UnsafePathError as exc:
            return f"Error: {exc}"
        data: bytes | None = None
        for argv in stages:
            exe = shutil.which(argv[0])
            if exe is None:
                return f"Error: {argv[0]} is not installed"
            proc = subprocess.run([exe, *argv[1:]], input=data, cwd=self.root, capture_output=True,
                                  timeout=20, env={"PATH": "/usr/bin:/bin:/opt/homebrew/bin:/usr/local/bin",
                                                   "LC_ALL": "C.UTF-8"})
            data = proc.stdout
            if proc.returncode not in (0, 1):
                return f"Error (exit {proc.returncode}): {proc.stderr.decode(errors='replace')[:1000]}"
        out = (data or b"").decode(errors="replace")
        return out[:20000] or "(no output)"

    # ----------------------------------------------------------- tool specs
    def specs(self, interface: str = "tools") -> dict[str, Tool]:
        filt = {"path_filter?": "path prefix or glob, e.g. 'topics/' or 'source/D3.md'",
                "date_range?": "[start, end] as YYYY[-MM[-DD]] strings (either may be null)",
                "top_k?": "int"}
        read = Tool("read_memory_file", "read a file with line numbers",
                    {"path": "workspace-relative path", "offset?": "first line (1-based)", "limit?": "max lines"},
                    self.read_memory_file)
        ls = Tool("list_memory_files", "list files under a directory (default: all memory)",
                  {"path?": "e.g. 'topics/' or 'timeline/2026'"}, self.list_memory_files)
        if interface == "shell":
            return {"shell": Tool("shell", "read-only shell in the workspace root: ls, find, rg, grep, cat, sed, "
                                  "head, tail, wc; pipes allowed, no redirects", {"command": "string"}, self.shell)}
        if interface == "memory_search":
            return {"memory_search": Tool("memory_search", "search Topic paragraphs and Source messages",
                                          {"query": "string", "mode?": "bm25 | dense | hybrid (default)", **filt},
                                          self.memory_search), ls.name: ls, read.name: read}
        return {
            "bm25_search": Tool("bm25_search", "keyword (BM25) search over Topic paragraphs and Source messages",
                                {"query": "string", **filt}, self.bm25_search),
            "embedding_search": Tool("embedding_search", "semantic (embedding) search over Topic paragraphs and "
                                     "Source messages", {"query": "string", **filt}, self.embedding_search),
            ls.name: ls, read.name: read,
        }
