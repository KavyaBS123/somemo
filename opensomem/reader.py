"""The Reader: y = Agent(q; M_t, tools). Strictly read-only."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .agent import describe_tools, run_agent
from .llm import LLMClient
from .logs import JsonlLogger
from .prompts import Prompts
from .tools import ReadOnlyTools
from .workspace import Workspace
from .writer import render_file, render_inventory, render_recent


@dataclass
class ReaderResult:
    answer: str
    evidence: list[str] = field(default_factory=list)
    turns: int = 0
    stopped: str = ""
    trajectory: list[dict[str, Any]] = field(default_factory=list)


class Reader:
    def __init__(self, ws: Workspace, client: LLMClient, *, prompts: Prompts, logger: JsonlLogger,
                 interface: str | None = None):
        self.ws, self.client, self.prompts, self.logger = ws, client, prompts, logger
        self.interface = interface or ws.cfg.reader.interface
        self.tools = ReadOnlyTools(ws.root, ws.cfg, ws.meta / "cache")

    def initial_context(self, question: str, date: str | None) -> str:
        cfg = self.ws.cfg
        core = (self.ws.root / cfg.core_path).read_text(encoding="utf-8")
        parts = [f"# Question\n{question}"]
        if date:
            parts.append(f"Question date: {date}")
        parts += [f"## Core: current contents of {cfg.core_path}\n{render_file(cfg.core_path, core)}",
                  f"## Recent memory units (newest first; index, not file contents)\n"
                  f"{render_recent(self.ws, cfg.reader.recent_k)}",
                  f"## Memory files (listing, not file contents)\n{render_inventory(self.ws)}",
                  "Use the tools to find and verify the answer, then reply with your final JSON."]
        return "\n\n".join(parts)

    def ask(self, question: str, date: str | None = None) -> ReaderResult:
        tools = self.tools.specs(self.interface)
        system = self.prompts.render(self.ws.cfg.reader.prompt, tools=describe_tools(tools))
        res = run_agent(self.client, system, self.initial_context(question, date), tools,
                        final_key="answer", max_turns=self.ws.cfg.reader.max_turns)
        final = res.final or {}
        ev = final.get("evidence") or []
        out = ReaderResult(answer=str(final.get("answer", "")) if res.final else "",
                           evidence=[str(e) for e in ev] if isinstance(ev, list) else [str(ev)],
                           turns=res.turns, stopped=res.stopped, trajectory=res.trajectory)
        self.logger.log("reader", "answer", question=question, date=date, model=self.client.name,
                        prompt=self.ws.cfg.reader.prompt, interface=self.interface, answer=out.answer,
                        evidence=out.evidence, turns=res.turns, stopped=res.stopped, trajectory=res.trajectory)
        return out
