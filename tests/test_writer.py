import json

from opensomem.config import LLMConfig
from opensomem.llm import LLMClient
from opensomem.system import SoMem
from opensomem.workspace import file_hashes

from conftest import S1, S2


def scripted(responses):
    return LLMClient(LLMConfig(provider="scripted"), script=list(responses))


def para(path, text, fn, id=None):
    op = {"op": "upsert_paragraph", "path": path, "text": text, "footnotes": fn}
    if id:
        op["id"] = id
    return op


def proposal(*ops):
    return json.dumps({"rationale": "r", "edits": list(ops)})


def make(tmp_path, writer=(), reader=(), **cfg):
    sm = SoMem(tmp_path / "mem", writer_client=scripted(writer), reader_client=scripted(reader))
    for k, v in cfg.items():
        sec, key = k.split("__")
        setattr(getattr(sm.cfg, sec), key, v)
    return sm


GOOD = proposal(para("topics/events.md", "Reading group on March 18 at Riverside Library.[^a]",
                     {"a": "Time: 2026-03-18; Sources: D1:1"}))


def test_writer_uses_tools_then_accepts(tmp_path):
    sm = make(tmp_path, writer=['{"tool": "list_memory_files", "args": {}}',
                                '{"tool": "read_memory_file", "args": {"path": "source/D1.md"}}', GOOD])
    rep = sm.ingest(S1, "2026-03-05")
    assert rep.write.accepted and rep.write.attempts == 1 and rep.write.turns == 3
    assert "Riverside Library" in (sm.ws.root / "topics/events.md").read_text()
    log = [json.loads(l) for l in (sm.ws.meta / "logs/writer.jsonl").read_text().splitlines()]
    assert [e["event"] for e in log if e["event"] in ("proposal", "accept", "trajectory")][-3:] == \
        ["proposal", "accept", "trajectory"]


def test_rejection_feedback_then_retry(tmp_path):
    bad = proposal(para("topics/events.md", "Reading group.[^a]", {"a": "Time: March; Sources: D5:1"}))
    sm = make(tmp_path, writer=[bad, GOOD])
    rep = sm.ingest(S1, "2026-03-05")
    assert rep.write.accepted and rep.write.attempts == 2
    assert any("D5:1" in e for e in rep.write.rejections[0])
    assert any("[time]" in e for e in rep.write.rejections[0])
    # The second LLM call saw the validator errors.
    traj = [json.loads(l) for l in (sm.ws.meta / "logs/writer.jsonl").read_text().splitlines()
            if '"trajectory"' in l][-1]["trajectory"]
    assert "REJECTED" in traj[0]["feedback"] and "D5:1" in traj[0]["feedback"]


def test_gives_up_after_max_retries_and_keeps_state(tmp_path):
    bad = proposal(para("topics/events.md", "x[^a]", {"a": "Sources: D9:9"}))
    sm = make(tmp_path, writer=[bad] * 4)
    sm.runtime.ingest_source(S1, "2026-03-05")
    before = file_hashes(sm.ws.root, "topics")
    out = sm.writer.write_session(1)
    assert not out.accepted and out.attempts == 4 and out.stopped == "gave_up"   # 1 + 3 retries
    assert file_hashes(sm.ws.root, "topics") == before


def test_periodic_reorganization_only_changed_files(tmp_path):
    sm = make(tmp_path, writer=[
        GOOD,                                              # session 1 write
        proposal(), proposal(),                            # session 2 write: no-op; reorg pass: no-op
    ], reorg__every_n_sessions=2)
    sm.ingest(S1, "2026-03-05")
    rep = sm.ingest(S2, "2026-03-12")
    assert rep.reorganized is not None and rep.reorganized.accepted
    traj = [json.loads(l) for l in (sm.ws.meta / "logs/writer.jsonl").read_text().splitlines()
            if '"trajectory"' in l and '"reorganize"' in l]
    assert traj and sm.ws.load_state()["sessions_since_reorg"] == 0
    # Nothing changed since: a further pass makes no LLM call.
    assert sm.reorganize().stopped == "nothing_changed"


def test_probe_triggers_repair(tmp_path):
    fix = proposal(para("topics/events.md", "Reading group on March 18 at Riverside Library.[^a]",
                        {"a": "Time: 2026-03-18; Sources: D1:1"}))
    sm = make(tmp_path, writer=[
        proposal(),                                                   # writer forgets everything
        '{"question": "Where is the reading group?", "answer": "Riverside Library"}',
        '{"correct": false, "reason": "missing"}',
        fix,                                                          # repair
    ], reader=['{"answer": "I do not know", "evidence": []}'], probe__enabled=True)
    rep = sm.ingest(S1, "2026-03-05")
    assert rep.probe["correct"] is False and rep.probe["repair_accepted"] is True
    assert "Riverside" in (sm.ws.root / "topics/events.md").read_text()


import pytest  # noqa: E402


@pytest.mark.parametrize("sep", [" ", ""])
def test_copied_anchor_in_text_is_not_duplicated(tmp_path, sep):
    """Live models sometimes echo the paragraph's `^id` into `text`; the runtime must not double it."""
    sm = make(tmp_path, writer=[GOOD])
    sm.ingest(S1, "2026-03-05")
    pid = sm.ws.topics()["topics/events.md"].paragraphs()[0].pid
    revised = f"Reading group moved to the Community Center.[^a]{sep}^{pid}"
    sm.writer.client = scripted([proposal(para("topics/events.md", revised,
                                               {"a": "Time: 2026-03-18; Sources: D1:1, D2:1"}, id=pid))])
    assert sm.ingest(S2, "2026-03-12").write.accepted
    raw = (sm.ws.root / "topics/events.md").read_text()
    assert raw.count(f"^{pid}") == 1, raw
    paras = sm.ws.topics()["topics/events.md"].paragraphs()
    assert [b.pid for b in paras] == [pid] and not paras[0].text.endswith(pid)


def test_core_is_fenced_in_writer_and_reader_context(tmp_path):
    """Unfenced, a live Writer copied the "## Memory files" / "## Recent memory units" context into Core."""
    sm = make(tmp_path, writer=[GOOD])
    sm.ingest(S1, "2026-03-05")
    for ctx in (sm.writer._context(), sm.reader().initial_context("q?", None)):
        core_block = ctx.split('<file path="topics/core.md">\n', 1)[1].split("\n</file>", 1)
        assert len(core_block) == 2, ctx
        inside, after = core_block
        assert inside.startswith("# Core") and "Memory files" not in inside and "Recent memory" not in inside
        assert "## Memory files (listing" in after and "## Recent memory units" in after
