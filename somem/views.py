"""Derived views. Pure deterministic code — no LLM calls.

Rebuilt from Topic after every accepted edit:

* Graph     ``views/relations.json`` + ``views/relations.md`` (outgoing links + backlinks)
* Timeline  ``timeline/YYYY.md``, ``timeline/YYYY/MM.md``, ``timeline/YYYY/MM/DD.md``
* Recent    ``views/recent.json`` + ``views/recent.md`` (K most recently created units)
* Inventory ``views/inventory.txt``
"""
from __future__ import annotations

import json
import posixpath
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import Config
from .markdown import TopicDoc, iter_links, plain_text, resolve_link_path, time_precision
from .workspace import load_topics


@dataclass
class Unit:
    id: str
    path: str
    line: int
    text: str
    headings: list[str]
    sources: list[str]
    times: list[str]


def collect_units(docs: dict[str, TopicDoc]) -> dict[str, Unit]:
    units: dict[str, Unit] = {}
    for path, doc in sorted(docs.items()):
        for i, b in enumerate(doc.blocks):
            if b.kind != "para" or not b.pid:
                continue
            sources: list[str] = []
            times: list[str] = []
            for _, _, ev in doc.evidence_for(b):
                if ev:
                    sources += [s for s in ev.sources if s not in sources]
                    if ev.time and ev.time not in times:
                        times.append(ev.time)
            units[b.pid] = Unit(b.pid, path, b.line, b.text, doc.heading_path(i), sources, times)
    return units


# ------------------------------------------------------------------------- graph

def build_graph(docs: dict[str, TopicDoc]) -> dict[str, Any]:
    where = {b.pid: p for p, d in docs.items() for b in d.paragraphs() if b.pid}
    nodes: dict[str, dict[str, Any]] = {pid: {"path": where[pid], "out": [], "back": []} for pid in sorted(where)}
    for path, doc in sorted(docs.items()):
        for b in doc.paragraphs():
            if not b.pid:
                continue
            for _, label, lpath, target in iter_links(b.text):
                if target not in nodes or target == b.pid:
                    continue
                edge = {"id": target, "label": label}
                if edge not in nodes[b.pid]["out"]:
                    nodes[b.pid]["out"].append(edge)
                    nodes[target]["back"].append({"id": b.pid, "label": label})
    edges = [[src, e["id"]] for src, n in nodes.items() for e in n["out"]]
    return {"nodes": nodes, "edges": edges}


def render_relations_md(graph: dict[str, Any], units: dict[str, Unit]) -> str:
    lines = ["# Relations", "", "Outgoing links and backlinks per memory unit (derived; do not edit).", ""]
    for pid, node in graph["nodes"].items():
        if not node["out"] and not node["back"]:
            continue
        lines.append(f"## ^{pid} — {node['path']}")
        lines.append("")
        lines.append(f"> {_short(units[pid].text)}")
        lines.append("")
        for e in node["out"]:
            lines.append(f"- links to ^{e['id']} ({graph['nodes'][e['id']]['path']}) as \"{e['label']}\"")
        for e in node["back"]:
            lines.append(f"- linked from ^{e['id']} ({graph['nodes'][e['id']]['path']}) as \"{e['label']}\"")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _short(text: str, n: int = 160) -> str:
    t = plain_text(text)
    return t if len(t) <= n else t[: n - 1] + "…"


# ---------------------------------------------------------------------- timeline

def timeline_path(time: str) -> str | None:
    prec = time_precision(time)
    if prec == "year":
        return f"timeline/{time}.md"
    if prec == "month":
        y, m = time.split("-")
        return f"timeline/{y}/{m}.md"
    if prec == "day":
        y, m, d = time.split("-")
        return f"timeline/{y}/{m}/{d}.md"
    return None


def build_timeline(docs: dict[str, TopicDoc]) -> dict[str, list[dict[str, Any]]]:
    """{timeline file: [entry, ...]} in deterministic (file, block, footnote) order."""
    files: dict[str, list[dict[str, Any]]] = {}
    for path, doc in sorted(docs.items()):
        for b in doc.paragraphs():
            if not b.pid:
                continue
            for label, statement, ev in doc.evidence_for(b):
                if not ev or not ev.time:
                    continue
                tp = timeline_path(ev.time)
                if tp is None:
                    continue
                files.setdefault(tp, []).append({
                    "time": ev.time, "statement": statement, "origin": f"{path}#^{b.pid}",
                    "path": path, "id": b.pid, "sources": ev.sources,
                })
    return files


def render_timeline_file(tp: str, entries: list[dict[str, Any]]) -> str:
    time = entries[0]["time"]
    lines = [f"# {time}", ""]
    for e in entries:
        rel = posixpath.relpath(e["path"], posixpath.dirname(tp))
        lines.append(f"- {e['statement']} — [{e['path']}#^{e['id']}]({rel}#^{e['id']}) — Sources: {', '.join(e['sources'])}")
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------------ recent

def update_registry(registry: dict[str, Any], docs: dict[str, TopicDoc], session: int | None,
                    created: str, aliases: dict[str, str] | None = None) -> dict[str, Any]:
    """Track creation order: new IDs get the next sequence number; vanished IDs drop out."""
    units = dict(registry.get("units", {}))
    seq = int(registry.get("seq", 0))
    present: list[tuple[str, str]] = []
    for path, doc in sorted(docs.items()):
        present += [(path, b.pid) for b in doc.paragraphs() if b.pid]
    ids = {pid for _, pid in present}
    for _, pid in present:
        if pid not in units:
            seq += 1
            units[pid] = {"seq": seq, "session": session, "created": created}
    for pid in [p for p in units if p not in ids]:
        del units[pid]
    return {"seq": seq, "units": units}


def recent_k(registry: dict[str, Any], units: dict[str, Unit], k: int) -> list[dict[str, Any]]:
    ordered = sorted((pid for pid in registry.get("units", {}) if pid in units),
                     key=lambda pid: -registry["units"][pid]["seq"])
    out = []
    for pid in ordered[:k]:
        u = units[pid]
        out.append({"id": pid, "path": u.path, "line": u.line, "headings": u.headings,
                    "text": u.text, "sources": u.sources,
                    "session": registry["units"][pid].get("session")})
    return out


def render_recent_md(items: list[dict[str, Any]]) -> str:
    lines = ["# Recent memory units", "", "Most recently created first (derived; do not edit).", ""]
    for it in items:
        loc = it["path"] + (" › " + " › ".join(it["headings"]) if it["headings"] else "")
        lines.append(f"- ^{it['id']} ({loc}; Sources: {', '.join(it['sources'])}): {_short(it['text'], 300)}")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------- inventory

def inventory(root: Path) -> list[str]:
    out = []
    for d in ("source", "topics", "timeline", "views"):
        base = Path(root) / d
        if base.exists():
            out += [p.relative_to(root).as_posix() for p in sorted(base.rglob("*")) if p.is_file()]
    return out


# ----------------------------------------------------------------------- rebuild

def rebuild_views(root: Path, cfg: Config, registry: dict[str, Any]) -> dict[str, Any]:
    """Regenerate timeline/ and views/ under ``root`` from its topics/."""
    root = Path(root)
    docs = load_topics(root)
    units = collect_units(docs)
    for d in ("timeline", "views"):
        if (root / d).exists():
            shutil.rmtree(root / d)
        (root / d).mkdir(parents=True)

    graph = build_graph(docs)
    (root / "views/relations.json").write_text(json.dumps(graph, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    (root / "views/relations.md").write_text(render_relations_md(graph, units), encoding="utf-8")

    for tp, entries in sorted(build_timeline(docs).items()):
        f = root / tp
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(render_timeline_file(tp, entries), encoding="utf-8")

    items = recent_k(registry, units, cfg.reader.recent_k)
    (root / "views/recent.json").write_text(json.dumps(items, indent=1) + "\n", encoding="utf-8")
    (root / "views/recent.md").write_text(render_recent_md(items), encoding="utf-8")

    inv = inventory(root)
    if "views/inventory.txt" not in inv:
        inv = sorted(inv + ["views/inventory.txt"])
    (root / "views/inventory.txt").write_text("\n".join(inv) + "\n", encoding="utf-8")
    return {"graph": graph, "units": units}
