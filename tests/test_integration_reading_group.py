"""The paper's running example, end to end.

Session 1 (Mar 5): plan the Mar 18 reading group at Riverside Library.
Session 2 (Mar 12): move it to the Community Center because the library is under repair.

Expected: ONE revised Topic paragraph citing both Source records, a Timeline entry for Mar 18,
Source untouched, and the Reader answers "March 18, Community Center, library repairs".

The Writer/Reader here are scripted *agents* (no API key needed): they make real tool calls and
build their outputs from the tool results, so the assertions depend on actual memory contents.
`test_reading_group_live` runs the same scenario against real models (pytest -m live).
"""
import json
import os
import re

import pytest

from opensomem.config import Config, LLMConfig
from opensomem.llm import LLMClient
from opensomem.markdown import plain_text
from opensomem.system import SoMem
from opensomem.workspace import file_hashes

SESSION_1 = ([{"speaker": "user", "text": "Let's plan the reading group for March 18 at Riverside Library."}], "2026-03-05")
SESSION_2 = ([{"speaker": "user", "text": "We need to move the reading group to the Community Center because the "
                                         "library is under repair."}], "2026-03-12")
QUESTION = "When and where is the meeting, and why did it move?"


def last_user(messages):
    return messages[-1]["content"]


def scripted_writer(system, messages):
    turn = sum(1 for m in messages if m["role"] == "assistant")
    first = messages[0]["content"]
    if "# New session D1" in first:
        if turn == 0:
            return json.dumps({"tool": "bm25_search", "args": {"query": "reading group", "path_filter": "topics/"}})
        return json.dumps({"rationale": "new event", "edits": [{
            "op": "upsert_paragraph", "path": "topics/events.md", "after_heading": "Events",
            "text": "The reading group meets on March 18[^d] at Riverside Library.[^p]",
            "footnotes": {"d": "Time: 2026-03-18; Sources: D1:1", "p": "Time: 2026-03-05; Sources: D1:1"}}]})
    if "# New session D2" in first:
        if turn == 0:
            return json.dumps({"tool": "bm25_search", "args": {"query": "reading group", "path_filter": "topics/"}})
        hits = json.loads(last_user(messages).split("\n", 1)[1])
        pid = hits[0]["id"]                       # revise the existing unit instead of adding a new one
        return json.dumps({"rationale": "venue changed; revise in place", "edits": [{
            "op": "upsert_paragraph", "id": pid,
            "text": "The reading group meets on March 18[^d] at the Community Center; it moved from Riverside "
                    "Library because the library is under repair.[^v]",
            "footnotes": {"d": "Time: 2026-03-18; Sources: D1:1, D2:1", "v": "Time: 2026-03-12; Sources: D1:1, D2:1"}}]})
    raise AssertionError("unexpected writer call")


def scripted_reader(system, messages):
    """Search Topic, list Timeline day files, read each, answer from what was read."""
    turn = sum(1 for m in messages if m["role"] == "assistant")
    obs = [m["content"] for m in messages if m["role"] == "user"][1:]   # tool results so far
    if turn == 0:
        return json.dumps({"tool": "bm25_search", "args": {"query": "reading group meeting moved", "path_filter": "topics/"}})
    if turn == 1:
        return json.dumps({"tool": "list_memory_files", "args": {"path": "timeline/"}})
    days = re.findall(r"timeline/\d{4}/\d{2}/\d{2}\.md", obs[1])
    if turn - 2 < len(days):
        return json.dumps({"tool": "read_memory_file", "args": {"path": days[turn - 2]}})
    hit = json.loads(obs[0].split("\n", 1)[1])[0]
    date = next(re.search(r"# (\d{4}-\d{2}-\d{2})", o).group(1) for o in obs[2:]
                if f"#^{hit['id']}" in o and "meets on" in o)
    return json.dumps({"answer": f"On {date}: {plain_text(hit['text'])}", "evidence": [hit["location"]]})


def build(tmp_path, writer, reader, cfg=None):
    return SoMem(tmp_path / "mem", cfg, writer_client=writer, reader_client=reader)


def check_memory(sm, source_before):
    docs = sm.ws.topics()
    units = [(p, b) for p, d in docs.items() for b in d.paragraphs()
             if "reading group" in b.text.lower() or "community center" in b.text.lower()]
    assert len(units) == 1, f"expected ONE revised paragraph, got {[(p, b.text) for p, b in units]}"
    path, block = units[0]
    doc = docs[path]
    cited = {s for _, _, ev in doc.evidence_for(block) if ev for s in ev.sources}
    assert {"D1:1", "D2:1"} <= cited
    text = block.text.lower()
    assert "community center" in text and "repair" in text
    day = sm.ws.root / "timeline/2026/03/18.md"
    assert day.exists() and day.read_text().startswith("# 2026-03-18")
    assert f"#^{block.pid}" in day.read_text()
    # Source untouched: bytes unchanged since ingest, and records verbatim.
    assert file_hashes(sm.ws.root, "source") == source_before
    recs = sm.ws.source.records()
    assert recs["D1:1"].text == SESSION_1[0][0]["text"] and recs["D2:1"].text == SESSION_2[0][0]["text"]
    assert sm.ws.source.verify(expected_digest=sm.ws.load_state()["source_digest"]) == []
    return block


def test_reading_group_scripted(tmp_path):
    writer = LLMClient(LLMConfig(provider="scripted"), script=scripted_writer)
    reader = LLMClient(LLMConfig(provider="scripted"), script=scripted_reader)
    sm = build(tmp_path, writer, reader)
    r1 = sm.ingest(*SESSION_1)
    first_id = sm.ws.topics()["topics/events.md"].paragraphs()[0].pid
    r2 = sm.ingest(*SESSION_2)
    assert r1.write.accepted and r2.write.accepted
    source_before = file_hashes(sm.ws.root, "source")

    block = check_memory(sm, source_before)
    assert block.pid == first_id, "the paragraph was revised in place (stable ID)"

    res = sm.ask(QUESTION, date="2026-03-15")
    a = res.answer.lower()
    assert "2026-03-18" in a and "community center" in a and "repair" in a
    assert file_hashes(sm.ws.root, "source") == source_before


@pytest.mark.live
def test_reading_group_live(tmp_path):
    """Real models: set SOMEM_LIVE_WRITER / SOMEM_LIVE_READER to provider/model and the API key env vars."""
    spec_w = os.environ.get("SOMEM_LIVE_WRITER", "anthropic/claude-sonnet-5-5")
    spec_r = os.environ.get("SOMEM_LIVE_READER", spec_w)
    cfg = Config()
    for llm, spec in ((cfg.writer.llm, spec_w), (cfg.reader.llm, spec_r)):
        llm.provider, _, llm.model = spec.partition("/")
        llm.base_url = os.environ.get("SOMEM_LIVE_BASE_URL") or llm.base_url
        llm.api_key_env = os.environ.get("SOMEM_LIVE_KEY_ENV") or llm.api_key_env
        llm.base_url = os.environ.get("SOMEM_LIVE_BASE_URL") or llm.base_url
        llm.api_key_env = os.environ.get("SOMEM_LIVE_KEY_ENV") or llm.api_key_env
    sm = SoMem(tmp_path / "mem", cfg)
    assert sm.ingest(*SESSION_1).write.accepted
    assert sm.ingest(*SESSION_2).write.accepted
    check_memory(sm, file_hashes(sm.ws.root, "source"))
    a = sm.ask(QUESTION, date="2026-03-15").answer.lower()
    a = " ".join(a.replace("*", " ").split())  # normalize unicode spaces and markdown bold
    assert ("march 18" in a or "18 march" in a or "2026-03-18" in a) and "community center" in a and "repair" in a
