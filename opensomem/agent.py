"""Provider-agnostic agent loop using a plain-text JSON protocol.

Each model turn must be one JSON object, either a tool call::

    {"thought": "...", "tool": "bm25_search", "args": {"query": "reading group"}}

or a final output containing ``final_key`` (``"edits"`` for the Writer,
``"answer"`` for the Reader). Tool results come back as user messages.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable

from .llm import LLMClient, LLMError


@dataclass
class Tool:
    name: str
    description: str
    params: dict[str, str]                  # name -> short description (append '?' to the name for optional)
    fn: Callable[..., Any]

    def describe(self) -> str:
        args = ", ".join(f"{k}: {v}" for k, v in self.params.items())
        return f"- {self.name}({args}) — {self.description}"


def describe_tools(tools: dict[str, Tool]) -> str:
    return "\n".join(t.describe() for t in tools.values())


_FENCE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.S)


def extract_json(text: str) -> dict[str, Any] | None:
    """Return the first JSON object in ``text`` (fenced blocks preferred)."""
    candidates = [m.group(1) for m in _FENCE.finditer(text)]
    dec = json.JSONDecoder()
    for c in candidates:
        try:
            obj = json.loads(c)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    for i, ch in enumerate(text):
        if ch == "{":
            try:
                obj, _ = dec.raw_decode(text[i:])
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                continue
    return None


@dataclass
class AgentResult:
    final: dict[str, Any] | None
    trajectory: list[dict[str, Any]] = field(default_factory=list)
    turns: int = 0
    stopped: str = ""                      # final | turn_limit | gave_up


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit] + f"\n…[truncated {len(text) - limit} chars]"


def run_agent(client: LLMClient, system: str, user: str, tools: dict[str, Tool], *, final_key: str,
              max_turns: int, on_final: Callable[[dict[str, Any]], str | None] | None = None,
              observation_limit: int = 12000) -> AgentResult:
    """Run the tool loop.

    ``on_final(obj)`` may return feedback text to keep going (e.g. validator
    errors for a rejected proposal); the turn budget then resets. Returning
    ``None`` ends the run; raising ``StopIteration`` ends it as ``gave_up``.
    """
    messages = [{"role": "user", "content": user}]
    res = AgentResult(final=None)
    turns_this_attempt = 0
    forced = False
    while True:
        if turns_this_attempt >= max_turns:
            if forced:
                res.stopped = "turn_limit"
                return res
            forced = True
            messages.append({"role": "user", "content":
                             f"Turn limit reached. Reply now with your final JSON object containing \"{final_key}\"; "
                             "do not call any more tools."})
        reply = client.complete(system, messages)
        res.turns += 1
        turns_this_attempt += 1
        messages.append({"role": "assistant", "content": reply})
        obj = extract_json(reply)
        step: dict[str, Any] = {"turn": res.turns, "raw": reply}
        if obj is None:
            step["error"] = "no JSON object"
            res.trajectory.append(step)
            messages.append({"role": "user", "content": "Your reply did not contain a JSON object. Reply with exactly one "
                             "JSON object: a tool call {\"tool\": ..., \"args\": {...}} or your final output."})
            continue
        if final_key in obj:
            step["final"] = obj
            res.trajectory.append(step)
            res.final = obj
            if on_final is None:
                res.stopped = "final"
                return res
            try:
                feedback = on_final(obj)
            except StopIteration:
                res.stopped = "gave_up"
                return res
            if feedback is None:
                res.stopped = "final"
                return res
            step["feedback"] = feedback
            messages.append({"role": "user", "content": feedback})
            turns_this_attempt, forced = 0, False
            continue
        name = obj.get("tool")
        args = obj.get("args") or {}
        step.update(tool=name, args=args)
        if forced:
            step["error"] = "tool call after turn limit"
            res.trajectory.append(step)
            res.stopped = "turn_limit"
            return res
        if name not in tools:
            obs = f"Error: unknown tool {name!r}. Available: {', '.join(tools)}."
        elif not isinstance(args, dict):
            obs = "Error: args must be a JSON object."
        else:
            try:
                out = tools[name].fn(**args)
                obs = out if isinstance(out, str) else json.dumps(out, ensure_ascii=False, indent=1)
            except TypeError as exc:
                obs = f"Error: bad arguments for {name}: {exc}"
            except LLMError:
                raise  # provider failure (e.g. embeddings quota): not the model's fault, never hide it
            except Exception as exc:  # tool errors are reported to the model, not raised
                obs = f"Error: {exc}"
        step["observation"] = _clip(obs, 2000)
        res.trajectory.append(step)
        messages.append({"role": "user", "content": f"Result of {name}:\n{_clip(obs, observation_limit)}"})
