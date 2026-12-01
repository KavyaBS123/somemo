"""The Writer: an LLM agent that proposes edits; the runtime decides."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from .agent import describe_tools, run_agent
from .llm import LLMClient
from .logs import JsonlLogger
from .prompts import Prompts
from .runtime import CommitResult, Runtime
from .tools import ReadOnlyTools
from .workspace import Workspace, file_hashes


@dataclass
class WriteOutcome:
    accepted: bool
    attempts: int = 0
    rejections: list[list[str]] = field(default_factory=list)
    rationale: str = ""
    edits: Any = None
    turns: int = 0
    stopped: str = ""


def render_file(path: str, text: str) -> str:
    """A file's contents as shown to a model: fenced, so the context that follows is not read as part of the
    file. (Unfenced, a live Writer copied the "## Memory files" and "## Recent memory units" context sections
    into Core when it rewrote it.)"""
    return f'<file path="{path}">\n{text.rstrip()}\n</file>'


def render_session(records) -> str:
    return "\n".join(f"[{r.id}] {r.speaker} (observed {r.observed}): {r.text}" for r in records)


def render_recent(ws: Workspace, k: int) -> str:
    p = ws.root / "views/recent.json"
    items = json.loads(p.read_text()) if p.exists() else []
    if not items:
        return "(none yet)"
    return "\n".join(f"- ^{it['id']} in {it['path']} (Sources: {', '.join(it['sources'])}): {it['text']}"
                     for it in items[:k])


def render_inventory(ws: Workspace) -> str:
    p = ws.root / "views/inventory.txt"
    lines = p.read_text().splitlines() if p.exists() else []
    # Source/timeline can grow large: summarize them, list topics fully.
    topics = [l for l in lines if l.startswith("topics/")]
    n_src = sum(1 for l in lines if l.startswith("source/D"))
    n_tl = sum(1 for l in lines if l.startswith("timeline/"))
    return "\n".join(topics + [f"source/: {n_src} session files (D1.md … D{n_src}.md)",
                               f"timeline/: {n_tl} files", "views/: relations.md, recent.md, inventory.txt"])


class Writer:
    def __init__(self, ws: Workspace, client: LLMClient, *, runtime: Runtime | None = None,
                 prompts: Prompts, logger: JsonlLogger):
        self.ws, self.client, self.prompts, self.logger = ws, client, prompts, logger
        self.runtime = runtime or Runtime(ws, logger)
        self.cfg = ws.cfg

    def _system(self, prompt_name: str, tools) -> str:
        return self.prompts.render(prompt_name, tools=describe_tools(tools), core_path=self.cfg.core_path,
                                   core_max_tokens=self.cfg.core.max_tokens)

    def _context(self) -> str:
        core = (self.ws.root / self.cfg.core_path).read_text(encoding="utf-8")
        return (f"## Core: current contents of {self.cfg.core_path}\n{render_file(self.cfg.core_path, core)}\n\n"
                f"## Memory files (listing for navigation, not file contents)\n{render_inventory(self.ws)}\n\n"
                f"## Recent memory units (index for navigation, not file contents)\n"
                f"{render_recent(self.ws, self.cfg.reader.recent_k)}\n")

    def _run(self, prompt_name: str, user: str, *, session: int | None, reason: str) -> WriteOutcome:
        tools_obj = ReadOnlyTools(self.ws.root, self.cfg, self.ws.meta / "cache")
        tools = tools_obj.specs("tools")
        system = self._system(prompt_name, tools)
        out = WriteOutcome(accepted=False)
        max_attempts = self.cfg.writer.max_retries + 1

        def on_final(obj: dict[str, Any]) -> str | None:
            out.attempts += 1
            out.edits, out.rationale = obj.get("edits"), str(obj.get("rationale", ""))
            self.logger.log("writer", "proposal", reason=reason, session=session, attempt=out.attempts,
                            prompt=prompt_name, model=self.client.name, rationale=out.rationale, edits=out.edits)
            res: CommitResult = self.runtime.commit(out.edits, session=session, reason=reason, attempt=out.attempts)
            if res.accepted:
                out.accepted = True
                return None
            errs = [str(e) for e in res.errors]
            out.rejections.append(errs)
            if out.attempts >= max_attempts:
                self.logger.log("writer", "give_up", reason=reason, session=session, attempts=out.attempts)
                raise StopIteration
            return ("REJECTED — the runtime did not apply your proposal. Validator errors:\n"
                    + "\n".join(f"- {e}" for e in errs)
                    + f"\n\nFix these and reply with a complete corrected proposal "
                      f"(attempt {out.attempts + 1} of {max_attempts}).")

        result = run_agent(self.client, system, user, tools, final_key="edits",
                           max_turns=self.cfg.writer.max_turns, on_final=on_final)
        out.turns, out.stopped = result.turns, result.stopped
        self.logger.log("writer", "trajectory", reason=reason, session=session, accepted=out.accepted,
                        turns=result.turns, stopped=result.stopped, trajectory=result.trajectory)
        return out

    # ------------------------------------------------------------ public API
    def write_session(self, session: int) -> WriteOutcome:
        records = self.ws.source.session_records(session)
        session_text = render_session(records)
        prefetch = ""
        if self.cfg.writer.prefetch_k:
            tools = ReadOnlyTools(self.ws.root, self.cfg, self.ws.meta / "cache")
            hits = tools.bm25_search(" ".join(r.text for r in records), path_filter="topics/",
                                     top_k=self.cfg.writer.prefetch_k)
            if hits:
                prefetch = "## Possibly related existing paragraphs\n" + "\n".join(
                    f"- {h['location']}: {h['text']}" for h in hits) + "\n\n"
        user = (f"# New session D{session}\n{session_text}\n\n{prefetch}{self._context()}\n"
                "Integrate this session into memory. Inspect relevant files first if needed, then reply with your "
                "final JSON proposal.")
        return self._run(self.cfg.writer.prompt, user, session=session, reason="write")

    def reorganize(self, files: list[str] | None = None) -> WriteOutcome:
        """Reorganize ``files`` (default: Topic files changed since the last pass)."""
        state = self.ws.load_state()
        current = file_hashes(self.ws.root, "topics")
        if files is None:
            snap = state.get("reorg_snapshot", {})
            files = sorted(p for p, h in current.items() if snap.get(p) != h)
        if not files:
            out = WriteOutcome(accepted=True, stopped="nothing_changed")
        else:
            user = ("# Reorganization pass\nFiles to review (changed since the last pass):\n"
                    + "\n".join(f"- {f}" for f in files) + f"\n\n{self._context()}\n"
                    "Read these files (and anything they relate to), then reply with your final JSON proposal.")
            out = self._run(self.cfg.writer.reorg_prompt, user, session=None, reason="reorganize")
        state = self.ws.load_state()
        state["reorg_snapshot"] = file_hashes(self.ws.root, "topics")
        state["sessions_since_reorg"] = 0
        self.ws.save_state(state)
        return out

    def repair(self, session: int, question: str, reference: str, answer: str) -> WriteOutcome:
        records = self.ws.source.session_records(session)
        user = (f"# Probe failure for session D{session}\nSession:\n{render_session(records)}\n\n"
                f"Probe question: {question}\nReference answer: {reference}\nReader's answer from memory: {answer}\n\n"
                f"{self._context()}\nRepair memory, then reply with your final JSON proposal.")
        return self._run(self.cfg.writer.repair_prompt, user, session=session, reason="repair")
