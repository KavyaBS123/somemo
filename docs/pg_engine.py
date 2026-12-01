"""Playground engine: runs the real opensomem package inside the browser (Pyodide, in a Web Worker).

The page sends JSON commands to ``handle``; progress, Writer/Reader steps, validator results and memory
snapshots go back through ``post`` (a JS function registered as the ``pgjs`` module).
"""
import json
import os
import shutil
import sys
import time
import traceback
import zipfile
from pathlib import Path

PKG_DIR = "/home/pyodide/site"
if PKG_DIR not in sys.path:
    zipfile.ZipFile("/tmp/opensomem.whl").extractall(PKG_DIR)
    sys.path.insert(0, PKG_DIR)

import opensomem.workspace as _wsmod  # noqa: E402

_wsmod.fcntl = None  # no inter-process file locks in the browser; one tab is the only writer

from opensomem.agent import extract_json  # noqa: E402
from opensomem.config import Config, LLMConfig  # noqa: E402
from opensomem.llm import LLMClient, LLMError, RetryableError  # noqa: E402
from opensomem.system import SoMem  # noqa: E402
from opensomem.views import build_timeline  # noqa: E402
from opensomem.workspace import load_topics  # noqa: E402

try:
    import pgjs

    def post(msg):
        pgjs.post(json.dumps(msg, default=str))
except ImportError:  # tests outside the browser
    POSTED = []

    def post(msg):
        POSTED.append(json.loads(json.dumps(msg, default=str)))

ROOT = Path("/mem")
STATE = {"sm": None, "mode": None}
KEY_ENV = "PLAYGROUND_API_KEY"


def _recover_failed_generation(text):
    """Some OpenAI-compatible hosts (e.g. Groq) reject a reply in which the model used native function calling
    ({"name": "x.read_memory_file", "arguments": {...}}), returning it as error.failed_generation. That attempted
    call is what we wanted; translate it into opensomem's plain-JSON protocol instead of failing."""
    try:
        err = json.loads(text).get("error") or {}
    except (ValueError, AttributeError):
        return None
    fg = err.get("failed_generation") if isinstance(err, dict) else None
    if not fg or err.get("code") != "tool_use_failed":
        return None
    try:
        obj = json.loads(fg)
    except ValueError:
        return str(fg)
    if isinstance(obj, list) and obj:
        obj = obj[0]
    if not isinstance(obj, dict):
        return str(fg)
    if "tool" in obj or "edits" in obj or "answer" in obj:
        return json.dumps(obj)
    name = str(obj.get("name") or obj.get("tool_name") or "").split(".")[-1]
    args = obj.get("arguments", obj.get("parameters", {}))
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            args = {}
    if isinstance(args, dict) and ("edits" in args or "answer" in args):
        return json.dumps(args)
    return json.dumps({"tool": name, "args": args if isinstance(args, dict) else {}})


def browser_transport(url, headers, body, timeout):
    """Synchronous XHR (allowed in a Web Worker). The key goes only to the provider's URL."""
    from js import XMLHttpRequest
    xhr = XMLHttpRequest.new()
    xhr.open("POST", url, False)
    xhr.setRequestHeader("content-type", "application/json")
    for k, v in headers.items():
        xhr.setRequestHeader(k, v)
    if "api.anthropic.com" in url:
        xhr.setRequestHeader("anthropic-dangerous-direct-browser-access", "true")
    try:
        xhr.send(json.dumps(body))
    except Exception as exc:  # network error or blocked by the browser
        raise LLMError(f"the request could not be sent ({exc}). Check the provider and your connection.") from None
    status, text = int(xhr.status), str(xhr.responseText or "")
    if status == 0:
        raise LLMError("the browser blocked the request. This provider may not accept calls from web pages.")
    if status == 429 or status >= 500:
        raise RetryableError(f"HTTP {status}: {text[:300]}")
    if status == 400:
        recovered = _recover_failed_generation(text)
        if recovered is not None:
            post({"type": "note", "text": "The model used its provider's native tool calling; translated it and carried on."})
            return {"choices": [{"message": {"content": recovered}}], "usage": {}}
    if status >= 400:
        raise LLMError(f"HTTP {status}: {text[:300]}")
    return json.loads(text)


def _ops(edits):
    out = []
    for e in edits if isinstance(edits, list) else []:
        if isinstance(e, dict):
            out.append({"op": str(e.get("op", "")), "path": str(e.get("path") or e.get("to") or ""),
                        "id": str(e.get("id") or "")})
    return out


class LiveClient(LLMClient):
    """Reports every model step to the page as it happens."""

    def complete(self, system, messages):
        post({"type": "thinking", "role": self.role})
        out = super().complete(system, messages)
        obj = extract_json(out) or {}
        if "tool" in obj:
            post({"type": "step", "role": self.role, "kind": "tool", "tool": str(obj.get("tool")),
                  "args": obj.get("args") if isinstance(obj.get("args"), dict) else {},
                  "thought": str(obj.get("thought", ""))[:300]})
        elif "edits" in obj:
            post({"type": "step", "role": self.role, "kind": "edits", "ops": _ops(obj.get("edits")),
                  "rationale": str(obj.get("rationale", ""))[:300]})
        elif "answer" in obj:
            post({"type": "step", "role": self.role, "kind": "answer"})
        else:
            post({"type": "step", "role": self.role, "kind": "raw", "text": out[:200]})
        return out


def _patch_logger(sm):
    original = sm.logger.log

    def log(stream, event, **data):
        original(stream, event, **data)
        if stream == "writer" and data.get("reason") != "ingest":
            if event == "reject":
                post({"type": "validator", "event": "reject", "attempt": data.get("attempt"),
                      "errors": [str(e) for e in data.get("errors", [])][:6]})
            elif event == "accept":
                post({"type": "validator", "event": "accept", "attempt": data.get("attempt"),
                      "touched": data.get("touched", []), "reason": data.get("reason")})
            elif event == "give_up":
                post({"type": "validator", "event": "give_up"})
    sm.logger.log = log


def snapshot():
    sm = STATE["sm"]
    root, core = sm.ws.root, sm.cfg.core_path
    docs = load_topics(root)
    files = []
    for path, doc in sorted(docs.items(), key=lambda kv: (kv[0] != core, kv[0])):
        blocks = []
        for b in doc.blocks:
            if b.kind == "heading":
                blocks.append({"k": "h", "level": b.heading_level, "text": b.text.lstrip("#").strip()})
            elif b.kind == "para":
                cites = [{"label": lab, "time": ev.time if ev else None, "sources": list(ev.sources) if ev else []}
                         for lab, _st, ev in doc.evidence_for(b)]
                blocks.append({"k": "p", "pid": b.pid, "text": b.text, "cites": cites})
        files.append({"path": path, "blocks": blocks})
    recs = sorted(sm.ws.source.records().values(), key=lambda r: (r.session, r.index))
    source = [{"id": r.id, "session": r.session, "speaker": r.speaker, "text": r.text, "observed": r.observed}
              for r in recs]
    timeline = [{"time": entries[0]["time"],
                 "entries": [{"statement": e["statement"], "origin": e["origin"], "sources": e["sources"]}
                             for e in entries]}
                for _f, entries in sorted(build_timeline(docs).items())]
    return {"files": files, "core": core, "source": source, "timeline": timeline}


def make_clients(c):
    if c["mode"] == "example":
        wr = LiveClient(LLMConfig(provider="scripted", model="example"), role="writer", script=list(c["writer_script"]))
        rd = LiveClient(LLMConfig(provider="scripted", model="example"), role="reader", script=list(c["reader_script"]))
        return wr, rd
    os.environ[KEY_ENV] = c["key"]
    provider = c["provider"]
    common = dict(model=c["model"], base_url=c.get("base_url") or None, api_key_env=KEY_ENV, temperature=0.0,
                  max_tokens=int(c.get("max_tokens") or 8192), timeout_s=180.0, max_retries=3, cache=False)
    wr = LiveClient(LLMConfig(provider=provider, **common), role="writer", transport=browser_transport, sleep=time.sleep)
    rd = LiveClient(LLMConfig(provider=provider, **common), role="reader", transport=browser_transport, sleep=time.sleep)
    return wr, rd


def reconfigure(c):
    """Switch provider, model or key and keep everything already in memory."""
    sm = STATE["sm"]
    wr, rd = make_clients(dict(c, mode="live"))
    sm.writer_client = sm.writer.client = wr
    sm.reader_client = rd
    sm.cfg.writer.llm, sm.cfg.reader.llm = wr.cfg, rd.cfg
    STATE["mode"] = "live"
    post({"type": "reconfigured", "snapshot": snapshot()})


def setup(c):
    if ROOT.exists():
        shutil.rmtree(ROOT)
    cfg = Config(seed=0)
    wr, rd = make_clients(c)
    cfg.writer.llm, cfg.reader.llm = wr.cfg, rd.cfg
    sm = SoMem(ROOT, cfg, writer_client=wr, reader_client=rd)
    _patch_logger(sm)
    STATE.update(sm=sm, mode=c["mode"])
    post({"type": "ready", "mode": c["mode"], "snapshot": snapshot()})


def tell(c):
    sm = STATE["sm"]
    try:
        rep = sm.ingest(c["messages"], c.get("date"))
    except LLMError as exc:
        post({"type": "error", "message": str(exc), "snapshot": snapshot()})
        return
    w = rep.write
    post({"type": "told", "session": rep.session, "ids": rep.source_ids, "accepted": w.accepted,
          "attempts": w.attempts, "stopped": w.stopped,
          "reorganized": None if rep.reorganized is None else rep.reorganized.accepted, "snapshot": snapshot()})


def ask(c):
    sm = STATE["sm"]
    try:
        res = sm.ask(c["question"], c.get("date"))
    except LLMError as exc:
        post({"type": "error", "message": str(exc)})
        return
    post({"type": "answered", "answer": res.answer, "evidence": res.evidence, "turns": res.turns,
          "stopped": res.stopped})


def handle(cmd_json):
    c = json.loads(cmd_json)
    try:
        if c["type"] == "setup":
            setup(c)
        elif STATE["sm"] is None:
            post({"type": "error", "message": "Choose the example or connect a provider first."})
        elif c["type"] == "reconfigure":
            reconfigure(c)
        elif c["type"] == "tell":
            tell(c)
        elif c["type"] == "ask":
            ask(c)
    except Exception as exc:  # report, never leave the page waiting
        post({"type": "error", "message": f"{type(exc).__name__}: {exc}",
              "detail": traceback.format_exc(limit=3)[-600:]})
