"""Source: immutable, append-only evidence archive. Written only by program code.

Layout::

    source/manifest.jsonl   canonical append-only log (records + per-file hashes)
    source/D<n>.md          human-readable rendering of session n (written once)
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass(frozen=True)
class SourceRecord:
    id: str            # D<session>:<message>
    session: int
    index: int
    speaker: str
    text: str
    observed: str      # timestamp as observed in the interaction (YYYY[-MM[-DD[THH:MM]]])
    sha256: str
    path: str          # workspace-relative file holding the rendering

    @property
    def date(self) -> str:
        return self.observed[:10]


class SourceIntegrityError(RuntimeError):
    pass


def _fence(text: str) -> str:
    longest = max((len(run) for run in text.split("\n") if set(run) == {"~"}), default=0)
    n = 3
    while "~" * n in text:
        n += 1
    return "~" * max(n, longest + 1, 3)


class SourceStore:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.dir = self.root / "source"
        self.manifest = self.dir / "manifest.jsonl"
        self._records: dict[str, SourceRecord] | None = None
        self._files: dict[str, str] | None = None

    # ----------------------------------------------------------------- reading
    def _load(self) -> None:
        records: dict[str, SourceRecord] = {}
        files: dict[str, str] = {}
        if self.manifest.exists():
            for line in self.manifest.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                entry = json.loads(line)
                if entry["type"] == "record":
                    data = {k: v for k, v in entry.items() if k != "type"}
                    records[data["id"]] = SourceRecord(**data)
                elif entry["type"] == "file":
                    files[entry["path"]] = entry["sha256"]
        self._records, self._files = records, files

    def records(self) -> dict[str, SourceRecord]:
        if self._records is None:
            self._load()
        return self._records  # type: ignore[return-value]

    def get(self, sid: str) -> SourceRecord | None:
        return self.records().get(sid)

    def session_count(self) -> int:
        return max((r.session for r in self.records().values()), default=0)

    def session_records(self, session: int) -> list[SourceRecord]:
        return sorted((r for r in self.records().values() if r.session == session), key=lambda r: r.index)

    def digest(self) -> str:
        """Hash over the manifest; changes iff something was appended or altered."""
        return sha256_file(self.manifest) if self.manifest.exists() else sha256_text("")

    def verify(self, root: Path | None = None, expected_digest: str | None = None) -> list[str]:
        """Check Source under ``root`` (default: own root) against the manifest.

        Returns a list of problems (empty == intact).
        """
        base = Path(root) if root else self.root
        errors: list[str] = []
        manifest = base / "source" / "manifest.jsonl"
        if expected_digest is not None:
            actual = sha256_file(manifest) if manifest.exists() else sha256_text("")
            if actual != expected_digest:
                errors.append("source/manifest.jsonl changed (digest mismatch)")
        store = SourceStore(base)
        try:
            store._load()
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            return errors + [f"source manifest unreadable: {exc}"]
        for rec in store.records().values():
            if sha256_text(rec.text) != rec.sha256:
                errors.append(f"source record {rec.id} text hash mismatch")
        for rel, digest in (store._files or {}).items():
            p = base / rel
            if not p.exists():
                errors.append(f"source file {rel} missing")
            elif sha256_file(p) != digest:
                errors.append(f"source file {rel} modified")
        known = set((store._files or {}).keys()) | {"source/manifest.jsonl"}
        if (base / "source").exists():
            for p in sorted((base / "source").rglob("*")):
                rel = p.relative_to(base).as_posix()
                if p.is_file() and rel not in known:
                    errors.append(f"unexpected file in source/: {rel}")
        return errors

    # ----------------------------------------------------------------- writing
    def append_session(self, messages: list[dict], date: str | None = None,
                       ingested: str | None = None) -> list[SourceRecord]:
        """Archive a session verbatim. Returns the new records.

        ``ingested`` overrides the wall-clock ingestion timestamp (evaluations pass a fixed value so the
        rendered Source, and therefore every prompt built from it, is reproducible)."""
        if not messages:
            raise ValueError("session has no messages")
        self.dir.mkdir(parents=True, exist_ok=True)
        session = self.session_count() + 1
        rel = f"source/D{session}.md"
        path = self.root / rel
        if path.exists():
            raise SourceIntegrityError(f"{rel} already exists; refusing to overwrite Source")
        ingested = ingested or datetime.now(timezone.utc).replace(microsecond=0).isoformat()
        records = []
        for i, msg in enumerate(messages, start=1):
            text = str(msg.get("text", msg.get("content", "")))
            speaker = str(msg.get("speaker", msg.get("role", "unknown")))
            observed = str(msg.get("time") or date or ingested)
            records.append(SourceRecord(
                id=f"D{session}:{i}", session=session, index=i, speaker=speaker,
                text=text, observed=observed, sha256=sha256_text(text), path=rel,
            ))
        lines = [f"# Session D{session}", ""]
        if date:
            lines.append(f"- Session date: {date}")
        lines += [f"- Ingested: {ingested}", ""]
        for r in records:
            fence = _fence(r.text)
            lines += [f"## {r.id}", "", f"- Speaker: {r.speaker}", f"- Observed: {r.observed}",
                      f"- SHA256: {r.sha256}", "", fence + "text", r.text, fence, ""]
        content = "\n".join(lines)
        # Write-once: exclusive create, then make read-only.
        with open(path, "x", encoding="utf-8") as fh:
            fh.write(content)
        os.chmod(path, 0o444)
        with self.manifest.open("a", encoding="utf-8") as fh:
            for r in records:
                fh.write(json.dumps({"type": "record", **asdict(r)}, ensure_ascii=False) + "\n")
            fh.write(json.dumps({"type": "file", "path": rel, "sha256": sha256_file(path)}) + "\n")
        self._records = None
        return records

    def render_line_index(self, sid: str) -> int:
        """1-based line of a record's heading inside its rendering (for search hits)."""
        rec = self.get(sid)
        if rec is None:
            return 0
        for i, line in enumerate((self.root / rec.path).read_text(encoding="utf-8").splitlines(), 1):
            if line == f"## {sid}":
                return i
        return 0
