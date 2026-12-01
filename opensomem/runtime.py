"""The runtime: propose → stage → apply → normalize/repair → validate → install.

This is the only code path that changes Topic (and the derived views).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from .edits import apply_edits
from .logs import JsonlLogger
from .validator import ValidationError, validate
from .views import rebuild_views, update_registry
from .workspace import Workspace, atomic_write, load_topics, now_iso


@dataclass
class CommitResult:
    accepted: bool
    errors: list[ValidationError] = field(default_factory=list)
    assigned_ids: list[str] = field(default_factory=list)
    touched: list[str] = field(default_factory=list)

    def error_text(self) -> str:
        return "\n".join(f"- {e}" for e in self.errors)


class Runtime:
    def __init__(self, ws: Workspace, logger: JsonlLogger | None = None):
        self.ws = ws
        self.logger = logger or JsonlLogger(ws.meta / "logs")

    def commit(self, edits: Any, *, session: int | None = None, reason: str = "write",
               attempt: int = 0) -> CommitResult:
        with self.ws.writing():
            return self._commit(edits, session=session, reason=reason, attempt=attempt)

    def _commit(self, edits: Any, *, session: int | None, reason: str, attempt: int) -> CommitResult:
        ws, cfg = self.ws, self.ws.cfg
        state = ws.load_state()
        with ws.stage() as st:
            res = apply_edits(st.root, edits, core_path=cfg.core_path, seed=cfg.seed,
                              salt=f"{session}:{state.get('edits_accepted', 0)}:{attempt}",
                              auto_assign_ids=cfg.validation.auto_assign_ids)
            errors = [ValidationError(rule, msg) for rule, msg in res.errors]
            errors += validate(st.root, cfg, live_source=ws.source, source_digest=state["source_digest"],
                               touched_paths=res.touched)
            result = CommitResult(not errors, errors, res.assigned_ids, sorted(set(res.touched)))
            if errors:
                state["edits_rejected"] = state.get("edits_rejected", 0) + 1
                ws.save_state(state)
                self.logger.log("writer", "reject", reason=reason, session=session, attempt=attempt,
                                errors=[str(e) for e in errors], edits=edits)
                return result
            registry = json.loads(st.registry_path.read_text()) if st.registry_path.exists() else {}
            registry = update_registry(registry, load_topics(st.root), session, now_iso(), res.aliases)
            atomic_write(st.registry_path, json.dumps(registry, indent=1, sort_keys=True))
            rebuild_views(st.root, cfg, registry)
            st.install()
        state["edits_accepted"] = state.get("edits_accepted", 0) + 1
        ws.save_state(state)
        self.logger.log("writer", "accept", reason=reason, session=session, attempt=attempt,
                        touched=result.touched, assigned_ids=result.assigned_ids, edits=edits)
        return result

    def ingest_source(self, messages: list[dict], date: str | None = None, ingested: str | None = None):
        """Append a session to Source (code only) and refresh views."""
        with self.ws.writing():
            return self._ingest_source(messages, date, ingested)

    def _ingest_source(self, messages: list[dict], date: str | None, ingested: str | None):
        records = self.ws.source.append_session(messages, date, ingested)
        state = self.ws.load_state()
        state["source_digest"] = self.ws.source.digest()
        self.ws.save_state(state)
        self.logger.log("source", "append", session=records[0].session, ids=[r.id for r in records])
        res = self.commit([], session=records[0].session, reason="ingest")
        assert res.accepted, res.error_text()
        return records
