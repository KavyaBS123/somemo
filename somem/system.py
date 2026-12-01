"""High-level facade: ingest sessions (write path) and ask questions (read path)."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .agent import extract_json
from .config import Config, load_config, prompts_dir
from .llm import LLMClient, make_client
from .logs import JsonlLogger
from .prompts import Prompts
from .reader import Reader, ReaderResult
from .runtime import Runtime
from .workspace import Workspace
from .writer import WriteOutcome, Writer, render_session


@dataclass
class IngestReport:
    session: int
    source_ids: list[str]
    write: WriteOutcome
    reorganized: WriteOutcome | None = None
    probe: dict[str, Any] | None = None
    usage: dict[str, Any] = field(default_factory=dict)


def load_session_file(path: Path) -> tuple[list[dict], str | None]:
    """JSON ``{"date":..., "messages":[{"speaker","text","time"?}]}`` (or a bare list of messages), or
    plain text with ``Speaker: text`` lines and an optional leading ``Date: YYYY-MM-DD`` line."""
    raw = Path(path).read_text(encoding="utf-8")
    if Path(path).suffix == ".json":
        data = json.loads(raw)
        if isinstance(data, list):
            return data, None
        return data["messages"], data.get("date")
    date, msgs = None, []
    for line in raw.splitlines():
        if not line.strip():
            continue
        if line.lower().startswith("date:") and not msgs:
            date = line.split(":", 1)[1].strip()
            continue
        if ":" in line and len(line.split(":", 1)[0]) <= 40:
            speaker, text = line.split(":", 1)
            msgs.append({"speaker": speaker.strip(), "text": text.strip()})
        elif msgs:
            msgs[-1]["text"] += "\n" + line
        else:
            msgs.append({"speaker": "unknown", "text": line})
    return msgs, date


class SoMem:
    def __init__(self, root: Path | str, cfg: Config | None = None, *, writer_client: LLMClient | None = None,
                 reader_client: LLMClient | None = None):
        root = Path(root)
        cfg = cfg or load_config(root)
        self.ws = Workspace(root, cfg) if (root / ".somem/state.json").exists() else Workspace.init(root, cfg)
        self.cfg = cfg
        self.logger = JsonlLogger(self.ws.meta / "logs")
        self.prompts = Prompts(prompts_dir(cfg))
        common = dict(seed=cfg.seed, workspace_meta=self.ws.meta, pricing=cfg.pricing, logger=self.logger)
        self.writer_client = writer_client or make_client(cfg.writer.llm, role="writer", **common)
        self.reader_client = reader_client or make_client(cfg.reader.llm, role="reader", **common)
        self.runtime = Runtime(self.ws, self.logger)
        self.writer = Writer(self.ws, self.writer_client, runtime=self.runtime, prompts=self.prompts,
                             logger=self.logger)

    def reader(self, interface: str | None = None) -> Reader:
        return Reader(self.ws, self.reader_client, prompts=self.prompts, logger=self.logger, interface=interface)

    # ------------------------------------------------------------- write path
    def ingest(self, messages: list[dict], date: str | None = None, ingested: str | None = None) -> IngestReport:
        with self.ws.writing():
            return self._ingest(messages, date, ingested)

    def _ingest(self, messages: list[dict], date: str | None, ingested: str | None) -> IngestReport:
        records = self.runtime.ingest_source(messages, date, ingested)
        session = records[0].session
        outcome = self.writer.write_session(session)
        report = IngestReport(session, [r.id for r in records], outcome)
        state = self.ws.load_state()
        state["sessions_since_reorg"] = state.get("sessions_since_reorg", 0) + 1
        self.ws.save_state(state)
        n = self.cfg.reorg.every_n_sessions
        if n and state["sessions_since_reorg"] >= n:
            report.reorganized = self.writer.reorganize()
        if self.cfg.probe.enabled:
            report.probe = self.probe(session)
        report.usage = self.usage()
        return report

    def reorganize(self, all_files: bool = False) -> WriteOutcome:
        with self.ws.writing():
            return self._reorganize(all_files)

    def _reorganize(self, all_files: bool) -> WriteOutcome:
        files = sorted(self.ws.topics()) if all_files else None
        return self.writer.reorganize(files)

    def probe(self, session: int) -> dict[str, Any]:
        """Post-write probe: question about the session → Reader → judge → targeted repair."""
        records = self.ws.source.session_records(session)
        qa = extract_json(self.writer_client.complete(
            self.prompts.render(self.cfg.probe.question_prompt),
            [{"role": "user", "content": render_session(records)}])) or {}
        q, ref = str(qa.get("question", "")), str(qa.get("answer", ""))
        if not q:
            return {"skipped": "no probe question"}
        ans = self.reader().ask(q).answer
        verdict = extract_json(self.writer_client.complete(
            self.prompts.render(self.cfg.probe.judge_prompt),
            [{"role": "user", "content": f"Question: {q}\nReference: {ref}\nCandidate: {ans}"}])) or {}
        result: dict[str, Any] = {"question": q, "reference": ref, "answer": ans,
                                  "correct": bool(verdict.get("correct")), "reason": verdict.get("reason")}
        if not result["correct"]:
            result["repair_accepted"] = self.writer.repair(session, q, ref, ans).accepted
        self.logger.log("writer", "probe", session=session, **result)
        return result

    # -------------------------------------------------------------- read path
    def ask(self, question: str, date: str | None = None, interface: str | None = None) -> ReaderResult:
        return self.reader(interface).ask(question, date)

    def usage(self) -> dict[str, Any]:
        return {"writer": self.writer_client.usage.as_dict(), "reader": self.reader_client.usage.as_dict()}
