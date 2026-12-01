"""Workspace layout, persistent runtime state, staging and atomic install."""
from __future__ import annotations

import json
import os
import shutil
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import DEFAULT_TOML, Config, load_config
from .markdown import TopicDoc, parse_topic
from .source import SourceStore, sha256_file

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX: no inter-process lock
    fcntl = None

SWAP_DIRS = ("topics", "timeline", "views")
META = ".somem"
LOCK_FILE = "write.lock"


class WorkspaceBusy(RuntimeError):
    """Another process is writing this workspace."""


# Held locks in this process, by workspace root: [depth, open lock file]. Lets nested write paths
# (CLI ingest loop -> SoMem.ingest -> Runtime.commit) share one lock instead of deadlocking on themselves.
_HELD: dict[str, list] = {}


def now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def load_topics(root: Path) -> dict[str, TopicDoc]:
    """Parse every Topic file under ``root/topics`` (workspace-relative keys)."""
    docs: dict[str, TopicDoc] = {}
    tdir = Path(root) / "topics"
    if not tdir.exists():
        return docs
    for p in sorted(tdir.rglob("*.md")):
        if p.is_file() and not p.is_symlink():
            rel = p.relative_to(root).as_posix()
            docs[rel] = parse_topic(p.read_text(encoding="utf-8"), rel)
    return docs


def file_hashes(root: Path, sub: str = "topics") -> dict[str, str]:
    base = Path(root) / sub
    if not base.exists():
        return {}
    return {p.relative_to(root).as_posix(): sha256_file(p) for p in sorted(base.rglob("*")) if p.is_file()}


class Workspace:
    def __init__(self, root: Path | str, cfg: Config | None = None):
        self.root = Path(root).resolve()
        self.cfg = cfg or load_config(self.root)
        self.source = SourceStore(self.root)
        self.meta = self.root / META

    # ------------------------------------------------------------------ locking
    @contextmanager
    def writing(self):
        """Exclusive write lock on the workspace across processes (re-entrant within one process).

        Two writers at once corrupt a run for good: Source is write-once, so a second ``ingest`` archives the
        same sessions again, and the first writer's proposals fail ``source_unchanged``. The lock is an
        ``flock`` on ``.somem/write.lock``, released by the OS if the process dies, so it never goes stale."""
        key = str(self.root)
        held = _HELD.get(key)
        if held is not None:
            held[0] += 1
            try:
                yield
            finally:
                held[0] -= 1
            return
        if fcntl is None:
            yield
            return
        self.meta.mkdir(parents=True, exist_ok=True)
        fh = open(self.meta / LOCK_FILE, "a+", encoding="utf-8")
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            fh.seek(0)
            holder = fh.read().strip() or "unknown process"
            fh.close()
            raise WorkspaceBusy(f"{self.root} is being written by another process ({holder}); "
                                "wait for it to finish (or stop it) and try again") from None
        try:
            fh.seek(0)
            fh.truncate()
            fh.write(f"pid {os.getpid()} since {now_iso()}")
            fh.flush()
            _HELD[key] = [1, fh]
            yield
        finally:
            _HELD.pop(key, None)
            fh.seek(0)
            fh.truncate()
            fcntl.flock(fh, fcntl.LOCK_UN)
            fh.close()

    # ------------------------------------------------------------------ setup
    @classmethod
    def init(cls, root: Path | str, cfg: Config | None = None, write_config: bool = True) -> "Workspace":
        root = Path(root)
        root.mkdir(parents=True, exist_ok=True)
        for d in ("source", "topics", "timeline", "views", f"{META}/logs", f"{META}/stage"):
            (root / d).mkdir(parents=True, exist_ok=True)
        if write_config and not (root / "somem.toml").exists():
            (root / "somem.toml").write_text(DEFAULT_TOML, encoding="utf-8")
        ws = cls(root, cfg)
        core = ws.root / ws.cfg.core_path
        if not core.exists():
            core.parent.mkdir(parents=True, exist_ok=True)
            core.write_text("# Core\n", encoding="utf-8")
        if not (ws.meta / "state.json").exists():
            ws.save_state({"source_digest": ws.source.digest(), "sessions_since_reorg": 0,
                           "reorg_snapshot": {}, "edits_accepted": 0, "edits_rejected": 0})
        if not (ws.meta / "units.json").exists():
            atomic_write(ws.meta / "units.json", json.dumps({"seq": 0, "units": {}}, indent=1))
        from .views import rebuild_views
        rebuild_views(ws.root, ws.cfg, ws.load_registry())
        return ws

    def exists(self) -> bool:
        return (self.meta / "state.json").exists()

    # ------------------------------------------------------------------ state
    def load_state(self) -> dict[str, Any]:
        return json.loads((self.meta / "state.json").read_text(encoding="utf-8"))

    def save_state(self, state: dict[str, Any]) -> None:
        atomic_write(self.meta / "state.json", json.dumps(state, indent=1, sort_keys=True))

    def load_registry(self) -> dict[str, Any]:
        p = self.meta / "units.json"
        if not p.exists():
            return {"seq": 0, "units": {}}
        return json.loads(p.read_text(encoding="utf-8"))

    # ---------------------------------------------------------------- topics
    def topics(self) -> dict[str, TopicDoc]:
        return load_topics(self.root)

    def read(self, rel: str) -> str:
        from .paths import resolve_inside
        return resolve_inside(self.root, rel).read_text(encoding="utf-8")

    # --------------------------------------------------------------- staging
    def stage(self) -> "Stage":
        self.recover()
        return Stage(self)

    def recover(self) -> None:
        """Roll back an install interrupted mid-swap (journal present)."""
        journal = self.meta / "install.json"
        if not journal.exists():
            return
        info = json.loads(journal.read_text(encoding="utf-8"))
        tx = Path(info["stage"])
        for d in SWAP_DIRS:
            old = tx / f"old_{d}"
            if old.exists():
                if (self.root / d).exists():
                    shutil.rmtree(self.root / d)
                os.replace(old, self.root / d)
        journal.unlink()


class Stage:
    """An isolated copy of the workspace (source + topics + views + registry).

    Edits are applied here; nothing touches the live workspace until
    :meth:`install`. Dropping the stage (``discard``) leaves the live state
    exactly as it was.
    """

    def __init__(self, ws: Workspace):
        self.ws = ws
        self.id = uuid.uuid4().hex[:12]
        self.dir = ws.meta / "stage" / self.id
        self.root = self.dir / "ws"
        self.root.mkdir(parents=True)
        for d in ("source",) + SWAP_DIRS:
            src = ws.root / d
            if src.exists():
                shutil.copytree(src, self.root / d, symlinks=True)
            else:
                (self.root / d).mkdir()
        shutil.copy2(ws.meta / "units.json", self.dir / "units.json") if (ws.meta / "units.json").exists() else None
        self.registry_path = self.dir / "units.json"

    def __enter__(self) -> "Stage":
        return self

    def __exit__(self, *exc) -> None:
        self.discard()

    def discard(self) -> None:
        if self.dir.exists():
            for p in self.dir.rglob("*"):
                if p.is_file() and not p.is_symlink():
                    os.chmod(p, 0o644)
            shutil.rmtree(self.dir, ignore_errors=True)

    def install(self) -> None:
        """Swap staged topics/timeline/views into the live workspace."""
        ws = self.ws
        journal = ws.meta / "install.json"
        atomic_write(journal, json.dumps({"stage": str(self.dir), "time": now_iso()}))
        for d in SWAP_DIRS:
            live = ws.root / d
            if live.exists():
                os.replace(live, self.dir / f"old_{d}")
            os.replace(self.root / d, live)
        if self.registry_path.exists():
            os.replace(self.registry_path, ws.meta / "units.json")
        journal.unlink()
        self.discard()
