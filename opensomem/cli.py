"""Command-line interface.

    opensomem [-w WORKSPACE] init
    opensomem [-w WORKSPACE] ingest SESSION_FILE [SESSION_FILE ...]
    opensomem [-w WORKSPACE] ask "QUESTION" [--date YYYY-MM-DD] [--interface tools|memory_search|shell] [--trace]
    opensomem [-w WORKSPACE] reorganize [--all]
    opensomem [-w WORKSPACE] inspect [PATH] [--graph ID]
    opensomem [-w WORKSPACE] validate | rebuild

Model selection: ``--writer-model provider/model`` and ``--reader-model provider/model``
(e.g. ``openai/gpt-4o``, ``gemini/gemini-2.5-pro``, ``local/llama3.1``), or ``somem.toml``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from .config import load_config
from .markdown import plain_text
from .workspace import Workspace, WorkspaceBusy


def _model_override(spec: str | None) -> dict:
    if not spec:
        return {}
    provider, _, model = spec.partition("/")
    return {"provider": provider, **({"model": model} if model else {})}


def _config(args):
    overrides: dict = {}
    if args.writer_model:
        overrides.setdefault("writer", {})["llm"] = _model_override(args.writer_model)
    if args.reader_model:
        overrides.setdefault("reader", {})["llm"] = _model_override(args.reader_model)
    return load_config(args.workspace if Path(args.workspace).exists() else None, overrides)


def _somem(args):
    from .system import SoMem
    return SoMem(args.workspace, _config(args))


def _ws(args) -> Workspace:
    ws = Workspace(args.workspace, _config(args))
    if not ws.exists():
        sys.exit(f"error: {args.workspace} is not a SoMem workspace (run `opensomem init` or `opensomem ingest` first)")
    return ws


# ----------------------------------------------------------------------------- commands

def cmd_init(args) -> int:
    ws = Workspace.init(args.workspace, _config(args))
    print(f"initialized SoMem workspace at {ws.root}")
    return 0


def cmd_ingest(args) -> int:
    from .system import load_session_file
    sm = _somem(args)
    rc = 0
    with sm.ws.writing():  # one lock for the whole command, so no other writer can slip in between files
        for f in args.files:
            rc |= _ingest_one(sm, f, load_session_file)
    print(f"usage: {json.dumps(sm.usage())}")
    return rc


def write_status(out) -> str:
    """One line on what the Writer did; says why memory was not updated when it was not."""
    if out.stopped == "nothing_changed":
        return "writer had nothing to do (nothing_changed: no Topic file changed since the last pass)"
    if out.accepted:
        return f"writer accepted after {out.attempts} attempt(s), {out.turns} turn(s)"
    why = {"turn_limit": "turn limit reached"}.get(out.stopped, out.stopped or "stopped")
    if out.attempts == 0:
        return f"writer made NO PROPOSAL ({why}) after {out.turns} turn(s); Topic unchanged"
    if out.stopped == "gave_up":
        return (f"writer proposal REJECTED by the validator on all {out.attempts} attempt(s) "
                f"({out.turns} turn(s)); Topic unchanged")
    return (f"writer proposal REJECTED by the validator ({out.attempts} attempt(s)), then {why} "
            f"after {out.turns} turn(s); Topic unchanged")


def _ingest_one(sm, f, load_session_file) -> int:
    messages, date = load_session_file(Path(f))
    rep = sm.ingest(messages, date)
    print(f"{f}: session D{rep.session} archived as {', '.join(rep.source_ids)}; {write_status(rep.write)}")
    for i, errs in enumerate(rep.write.rejections, 1):
        print(f"  attempt {i} rejected:")
        for e in errs:
            print(f"    {e}")
    if rep.reorganized:
        print("  reorganization: " + write_status(rep.reorganized).replace("writer ", "", 1))
    if rep.probe:
        print(f"  probe: {json.dumps(rep.probe)}")
    return 0 if rep.write.accepted else 1


def cmd_ask(args) -> int:
    sm = _somem(args)
    res = sm.ask(args.question, date=args.date, interface=args.interface)
    if args.trace:
        for step in res.trajectory:
            if "tool" in step:
                print(f"[{step['turn']}] {step['tool']}({json.dumps(step.get('args'))})", file=sys.stderr)
    print(res.answer or f"(no answer: {res.stopped})")
    if res.evidence:
        print(f"evidence: {', '.join(res.evidence)}")
    return 0 if res.answer else 1


def cmd_reorganize(args) -> int:
    out = _somem(args).reorganize(all_files=args.all)
    print("reorganization: " + write_status(out).replace("writer ", "", 1))
    for i, errs in enumerate(out.rejections, 1):
        print(f"  attempt {i} rejected: " + "; ".join(errs))
    return 0 if out.accepted else 1


def _tree(root: Path) -> str:
    lines = [root.name + "/"]
    for d in ("source", "topics", "timeline", "views"):
        base = root / d
        if not base.exists():
            continue
        lines.append(f"├── {d}/")
        for p in sorted(base.rglob("*")):
            depth = len(p.relative_to(base).parts)
            lines.append("│   " + "    " * (depth - 1) + "├── " + p.name + ("/" if p.is_dir() else ""))
    return "\n".join(lines)


def cmd_inspect(args) -> int:
    ws = _ws(args)
    if args.graph:
        pid = args.graph.lstrip("^")
        graph = json.loads((ws.root / "views/relations.json").read_text())
        node = graph["nodes"].get(pid)
        if node is None:
            print(f"no paragraph ^{pid}")
            return 1
        from .views import collect_units
        units = collect_units(ws.topics())
        u = units[pid]
        print(f"^{pid}  {u.path}:{u.line}  ({' › '.join(u.headings)})")
        print(f"  {plain_text(u.text)}")
        print(f"  sources: {', '.join(u.sources)}   times: {', '.join(u.times) or '-'}")
        for e in node["out"]:
            print(f"  → ^{e['id']} [{e['label']}] {units[e['id']].path}: {plain_text(units[e['id']].text)[:100]}")
        for e in node["back"]:
            print(f"  ← ^{e['id']} [{e['label']}] {units[e['id']].path}: {plain_text(units[e['id']].text)[:100]}")
        return 0
    if args.path:
        print(ws.read(args.path), end="")
        return 0
    print(_tree(ws.root))
    st = ws.load_state()
    print(f"\nsessions: {ws.source.session_count()}  units: {len(ws.load_registry()['units'])}  "
          f"accepted commits: {st.get('edits_accepted', 0)}  rejected: {st.get('edits_rejected', 0)}")
    return 0


def cmd_validate(args) -> int:
    from .validator import validate
    ws = _ws(args)
    errs = validate(ws.root, ws.cfg, live_source=ws.source, source_digest=ws.load_state()["source_digest"])
    for e in errs:
        print(e)
    print("OK" if not errs else f"{len(errs)} error(s)")
    return 0 if not errs else 1


def cmd_rebuild(args) -> int:
    from .runtime import Runtime
    res = Runtime(_ws(args)).commit([], reason="rebuild")
    print("views rebuilt" if res.accepted else res.error_text())
    return 0 if res.accepted else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="opensomem", description="opensomem: an open implementation of SoMem, self-organized Markdown memory for LLM agents")
    p.add_argument("-w", "--workspace", default=os.environ.get("SOMEM_WORKSPACE", "memory"),
                   help="workspace directory (default: $SOMEM_WORKSPACE or ./memory)")
    p.add_argument("--writer-model", help="provider/model for the Writer, e.g. anthropic/claude-sonnet-5-5")
    p.add_argument("--reader-model", help="provider/model for the Reader, e.g. openai/gpt-4o")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("init", help="create an empty workspace").set_defaults(fn=cmd_init)
    s = sub.add_parser("ingest", help="archive session file(s) and run the Writer")
    s.add_argument("files", nargs="+")
    s.set_defaults(fn=cmd_ingest)
    s = sub.add_parser("ask", help="answer a question from memory")
    s.add_argument("question")
    s.add_argument("--date", help="question date (YYYY-MM-DD)")
    s.add_argument("--interface", choices=["tools", "memory_search", "shell"])
    s.add_argument("--trace", action="store_true", help="print the Reader's tool calls to stderr")
    s.set_defaults(fn=cmd_ask)
    s = sub.add_parser("reorganize", help="reorganize Topic files changed since the last pass")
    s.add_argument("--all", action="store_true", help="final pass over the whole Topic tree")
    s.set_defaults(fn=cmd_reorganize)
    s = sub.add_parser("inspect", help="show the workspace tree, a file, or a paragraph's graph links")
    s.add_argument("path", nargs="?")
    s.add_argument("--graph", metavar="ID")
    s.set_defaults(fn=cmd_inspect)
    sub.add_parser("validate", help="run the validator on the live workspace").set_defaults(fn=cmd_validate)
    sub.add_parser("rebuild", help="rebuild derived views").set_defaults(fn=cmd_rebuild)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.fn(args)
    except WorkspaceBusy as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
