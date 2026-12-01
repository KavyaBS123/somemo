import json

import pytest

from opensomem.config import LLMConfig
from opensomem.llm import LLMClient
from opensomem.runtime import Runtime
from opensomem.search import date_overlaps
from opensomem.system import SoMem
from opensomem.tools import ReadOnlyTools
from opensomem.workspace import file_hashes

from conftest import VALID_EVENTS, VALID_PLACES


@pytest.fixture
def filled(ws):
    assert Runtime(ws).commit([{"op": "write_file", "path": "topics/events.md", "content": VALID_EVENTS},
                               {"op": "write_file", "path": "topics/places.md", "content": VALID_PLACES}]).accepted
    return ws


def everything(ws):
    return {d: file_hashes(ws.root, d) for d in ("source", "topics", "timeline", "views")}


def test_bm25_hits_topic_and_source(filled):
    t = ReadOnlyTools(filled.root, filled.cfg)
    hits = t.bm25_search("Community Center library repair")
    kinds = {h["kind"] for h in hits}
    assert kinds == {"topic", "source"}
    top_topic = next(h for h in hits if h["kind"] == "topic")
    assert top_topic["location"].startswith("topics/") and "#^" in top_topic["location"]
    src = next(h for h in hits if h["kind"] == "source")
    assert src["id"] == "D2:1" and src["location"].startswith("source/D2.md:")


def test_filters(filled):
    t = ReadOnlyTools(filled.root, filled.cfg)
    assert all(h["path"].startswith("source/") for h in t.bm25_search("reading group", path_filter="source/"))
    hits = t.bm25_search("reading group", date_range=["2026-03-18", "2026-03-18"])
    assert [h["id"] for h in hits] == ["4a8b10cd"]
    hits = t.bm25_search("reading group library", date_range=["2026-03-01", "2026-03-06"])
    # D1:1 (observed 2026-03-05) and places.md (Time 2026-03, overlaps) match; the Mar 18 paragraph does not.
    assert {h["id"] for h in hits} == {"D1:1", "7c91e2ab"}


def test_date_overlap_semantics():
    assert date_overlaps(["2026-03"], ["2026-03-18", "2026-03-18"])        # month contains day
    assert date_overlaps(["2026-03-18"], ["2026-03", None])
    assert not date_overlaps(["2026-02-28"], ["2026-03", "2026-04"])
    assert date_overlaps(["2026-03-05"], "2026-03-01..2026-03-10")


def test_embedding_search_ranks_semantic_neighbour(filled):
    t = ReadOnlyTools(filled.root, filled.cfg)
    hits = t.embedding_search("community centre venue", path_filter="topics/")
    assert hits[0]["id"] in {"7c91e2ab", "4a8b10cd"}
    assert t.memory_search("library repair", mode="hybrid")


def test_read_and_list(filled):
    t = ReadOnlyTools(filled.root, filled.cfg)
    assert "topics/events.md" in t.list_memory_files()
    out = t.read_memory_file("topics/events.md", offset=5, limit=1)
    assert "    5\tThe reading group meets on March 18" in out and "more lines" in out


@pytest.mark.parametrize("path", ["../x", "/etc/passwd", ".somem/state.json", "somem.toml", "topics/../../x"])
def test_reads_confined(filled, path):
    with pytest.raises(Exception):
        ReadOnlyTools(filled.root, filled.cfg).read_memory_file(path)


@pytest.mark.parametrize("cmd,ok", [
    ("ls topics", True), ("rg -n Community topics", True), ("grep -rn library source", True),
    ("cat topics/events.md | grep March", True), ("sed -n 1,3p topics/events.md", True),
    ("find . -name '*.md'", True),
    ("rm topics/events.md", False), ("sed -i s/a/b/ topics/events.md", False),
    ("find . -delete", False), ("sed -n 1w/tmp/x topics/events.md", False), ("sed -n 1e topics/events.md", False), ("cat /etc/passwd", False), ("cat ../x", False),
    ("echo hi > topics/x.md", False), ("cat topics/events.md; rm x", False), ("cat $(echo x)", False),
    ("rg --file=/etc/passwd x", False), ("cat .somem/state.json", False),
])
def test_shell_allowlist(filled, cmd, ok):
    before = everything(filled)
    out = ReadOnlyTools(filled.root, filled.cfg).shell(cmd)
    assert out.startswith("Error") != ok, out
    assert everything(filled) == before


def test_reader_trajectory_and_readonly(filled, tmp_path):
    script = [
        '{"tool": "bm25_search", "args": {"query": "reading group meeting"}}',
        '{"tool": "read_memory_file", "args": {"path": "timeline/2026/03/18.md"}}',
        '{"tool": "read_memory_file", "args": {"path": "source/D2.md"}}',
        '{"answer": "March 18 at the Community Center", "evidence": ["D1:1", "D2:1"]}',
    ]
    seen = []

    def llm(system, messages):
        seen.append(messages[0]["content"])
        return script[len(seen) - 1]
    before = everything(filled)
    sm = SoMem(filled.root, filled.cfg, writer_client=LLMClient(LLMConfig(provider="scripted"), script=[]),
               reader_client=LLMClient(LLMConfig(provider="scripted"), script=llm))
    res = sm.ask("When is the meeting?", date="2026-03-15")
    assert res.answer == "March 18 at the Community Center" and res.turns == 4
    assert [s.get("tool") for s in res.trajectory[:3]] == ["bm25_search", "read_memory_file", "read_memory_file"]
    ctx = seen[0]
    assert "Question date: 2026-03-15" in ctx and "## Core" in ctx and "Recent memory units" in ctx
    assert "topics/events.md" in ctx
    assert everything(filled) == before
    log = json.loads((filled.meta / "logs/reader.jsonl").read_text().splitlines()[-1])
    assert log["answer"] == res.answer and len(log["trajectory"]) == 4


@pytest.mark.parametrize("interface,tool", [("memory_search", "memory_search"), ("shell", "shell")])
def test_alternative_interfaces(filled, interface, tool):
    args = {"query": "Community Center"} if tool == "memory_search" else {"command": "rg -n Community topics"}
    script = [json.dumps({"tool": tool, "args": args}), '{"answer": "Community Center"}']
    sm = SoMem(filled.root, filled.cfg, writer_client=LLMClient(LLMConfig(provider="scripted"), script=[]),
               reader_client=LLMClient(LLMConfig(provider="scripted"), script=script))
    res = sm.ask("Where?", interface=interface)
    assert res.answer == "Community Center"
    assert "Community Center" in res.trajectory[0]["observation"]
