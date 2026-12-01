"""Path safety: every path an agent supplies must stay inside the workspace."""
from __future__ import annotations

import posixpath
from pathlib import Path


class UnsafePathError(ValueError):
    pass


def check_rel_path(path: object, *, prefix: str | None = None, suffix: str | None = None) -> str:
    """Validate a workspace-relative POSIX path supplied by an agent.

    Rejects non-strings, absolute paths, drive letters, backslashes, NUL,
    ``..`` traversal, hidden components and (optionally) wrong prefix/suffix.
    Returns the normalized path.
    """
    if not isinstance(path, str) or not path.strip():
        raise UnsafePathError(f"path must be a non-empty string, got {path!r}")
    p = path.strip()
    if "\x00" in p or "\\" in p:
        raise UnsafePathError(f"illegal character in path {path!r}")
    if p.startswith("/") or p.startswith("~") or (len(p) > 1 and p[1] == ":"):
        raise UnsafePathError(f"absolute paths are not allowed: {path!r}")
    parts = p.split("/")
    if any(part in ("..",) for part in parts):
        raise UnsafePathError(f"path traversal is not allowed: {path!r}")
    norm = posixpath.normpath(p)
    if norm.startswith("..") or norm == ".":
        raise UnsafePathError(f"path escapes the workspace: {path!r}")
    if any(part.startswith(".") for part in norm.split("/")):
        raise UnsafePathError(f"hidden path components are not allowed: {path!r}")
    if prefix and not (norm == prefix.rstrip("/") or norm.startswith(prefix)):
        raise UnsafePathError(f"path must be under {prefix!r}: {path!r}")
    if suffix and not norm.endswith(suffix):
        raise UnsafePathError(f"path must end with {suffix!r}: {path!r}")
    return norm


def resolve_inside(root: Path, rel: str) -> Path:
    """Resolve ``rel`` under ``root`` following symlinks; refuse escapes."""
    root_r = Path(root).resolve()
    target = (root_r / rel).resolve()
    if target != root_r and root_r not in target.parents:
        raise UnsafePathError(f"path resolves outside the workspace: {rel!r}")
    return target
