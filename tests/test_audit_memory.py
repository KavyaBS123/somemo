"""Offline tests for eval/audit_memory.py (scripted Writer, fake judge transport; no network)."""
import json
import re

import pytest

from eval import audit_memory as A
from eval.llmcache import EvalLLMClient
from eval.transport import QuotaExhausted
from opensomem.config import LLMConfig
from opensomem.llm import LLMClient
from opensomem.system import SoMem

S1 = ([{"speaker": "Ann", "text": "I adopted a dog named Biscuit yesterday."},
       {"speaker": "Bob", "text": "I play the cello."}], "2023-05-08")
S2 = ([{"speaker": "Ann", "text": "Biscuit the dog loves the beach."}], "2023-06-12")


def para(path, heading, text, fn, **kw):
    return {"op": "upsert_paragraph", "path": path, "after_heading": heading, "text": text, "footnotes": fn, **kw}


def proposal(*ops):
    return json.dumps({"rationale": "r", "edits": list(ops)})


WRITER = [
    # Session 1, attempt 1: cites a Source that does not exist -> rejected by the validator.
    proposal(para("topics/pets.md", "Pets", "Ann adopted a dog named Biscuit.[^a]",
                  {"a": "Time: 2023-05-07; Sources: D9:9"})),
    # Attempt 2: accepted. Core gets an event detail; Bob's cello claim cites the wrong record.
    proposal(para("topics/pets.md", "Pets", "Ann adopted a dog named Biscuit.[^a]",
                  {"a": "Time: 2023-05-08; Sources: D1:1"}),
             para("topics/people.md", "People", "Bob plays the cello and the violin.[^a]",
                  {"a": "Time: 2023-05-08; Sources: D1:1"}),
             para("topics/core.md", "Core", "On May 7, 2023 Ann adopted Biscuit.[^a]",
                  {"a": "Time: 2023-05-07; Sources: D1:1"})),
    # Session 2: a near-duplicate of the pets paragraph in another file.
    proposal(para("topics/animals.md", "Animals", "Ann adopted a small dog named Biscuit.[^a]",
                  {"a": "Time: 2023-05-07; Sources: D1:1"}),
             para("topics/animals.md", "Animals", "Biscuit loves the beach.[^b]",
                  {"b": "Time: 2023-06-12; Sources: D2:1"})),
]


@pytest.fixture
def ws(tmp_path):
    writer = LLMClient(LLMConfig(provider="scripted"), script=list(WRITER))
    reader = LLMClient(LLMConfig(provider="scripted"), script=[])
    sm = SoMem(tmp_path / "mem", writer_client=writer, reader_client=reader)
    assert sm.ingest(*S1).write.accepted
    assert sm.ingest(*S2).write.accepted
    return tmp_path / "mem"


def fake_judge(url, headers, body, timeout):
    """Unsupported if the claim mentions the violin; Time is the event date unless it is the mention date of
    'yesterday' (2023-05-08); a Core paragraph about adopting is an event."""
    user = body["messages"][-1]["content"]
    assert body["messages"][0]["content"].startswith("You audit one paragraph")
    cits = []
    for cid, time, claim in re.findall(r"- (c\d+) \(marker \[\^\w+\]\): Time: (\S+);.*\n  claim: (.*)", user):
        cits.append({"id": cid, "supported": "violin" not in claim,
                     "time_is_event_date": None if "cello" in claim else (time != "2023-05-08" or "beach" in claim),
                     "reason": "test"})
    core = ("event" if "adopted" in user else "durable") if "CORE PARAGRAPH" in user else None
    out = json.dumps({"citations": cits, "core_kind": core})
    return {"choices": [{"message": {"content": out}}], "usage": {"prompt_tokens": 50, "completion_tokens": 5}}


class Count:
    def __init__(self, inner):
        self.inner, self.n = inner, 0

    def __call__(self, *a):
        self.n += 1
        return self.inner(*a)


def client(tmp_path, transport):
    cfg = LLMConfig(provider="openai", model="judge-x", base_url="http://x", api_key_env="NVIDIA_API_KEY")
    return EvalLLMClient(cfg, cache_dir=tmp_path / "cache", role="audit_judge", transport=transport)


@pytest.fixture(autouse=True)
def _key(monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", "test")


def test_writer_log_runs_and_reasons(ws):
    w = A.writer_log_report(ws)
    assert (w["proposals"], w["accepted"], w["rejected"]) == (3, 2, 1)
    assert w["rejection_rate"] == pytest.approx(1 / 3)
    assert w["sessions"] == 2 and w["sessions_first_try"] == 1 and w["sessions_after_retry"] == 1
    assert [r["attempts"] for r in w["runs"]] == [2, 1]
    assert w["errors_by_rule"] == {"source_refs": 1}
    assert w["top_reasons"][0][0] == "[source_refs] <file>: footnote [^<fn>]: Source D<s>:<m> does not exist"


def test_full_audit_with_judge(ws, tmp_path):
    t = Count(fake_judge)
    r = A.audit(ws, client=client(tmp_path, t))
    c = r["citations"]
    assert c["citations"] == 5 and c["citations_judged"] == 5 and c["unsupported"] == 1
    assert c["wrong_citation_rate"] == pytest.approx(0.2)
    assert c["unsupported_items"][0]["claim"].startswith("Bob plays the cello")
    # Times judged: 4 (cello -> null); the pets paragraph uses the mention date of "yesterday".
    assert c["times_judged"] == 4 and c["time_not_event_date"] == 1
    assert c["wrong_time_items"][0]["path"] == "topics/pets.md"
    assert t.n == 5  # one call per paragraph (core, 2x animals, people, pets)

    assert r["core"]["core_event_judge"] == 1 and r["core"]["core_event_heuristic"] == 1
    sig = r["core"]["items"][0]["signals"]
    assert "day-precision Time" in sig and any("May 7" in s for s in sig)

    dups = r["duplicates"]
    pairs = {(d["a"].split("#")[0], d["b"].split("#")[0]) for d in dups}
    assert ("topics/animals.md", "topics/pets.md") in pairs and all(d["kind"] == "near-duplicate" for d in dups)

    text = A.format_summary(r)
    assert "Wrong-citation rate" in text and "20.0% (1/5)" in text and "33.3%" in text


def test_judge_calls_are_cached_persistently(ws, tmp_path):
    A.audit(ws, client=client(tmp_path, fake_judge))

    def boom(*a):
        raise AssertionError("network call on rerun")
    r = A.audit(ws, client=client(tmp_path, boom))
    assert r["judge_calls"]["requests"] == 5 and r["judge_calls"]["cache_hits"] == 5
    assert r["citations"]["unsupported"] == 1


def test_no_judge_mode_makes_no_calls_and_reports_no_rates(ws, capsys):
    assert A.main([str(ws), "--no-judge"]) == 0
    out = capsys.readouterr().out
    assert "not judged (--no-judge)" in out and "Validator rejection rate" in out
    assert "Core paragraphs with event details: judge / heuristic  n/a / 1" in out


def test_unparsed_reply_is_not_counted(ws, tmp_path):
    def mumble(*a):
        return {"choices": [{"message": {"content": "looks fine to me"}}], "usage": {}}
    r = A.audit(ws, client=client(tmp_path, mumble))
    assert r["citations"]["citations_judged"] == 0 and r["citations"]["wrong_citation_rate"] is None
    assert r["citations"]["unjudged_paragraphs"] == 5


def test_quota_stops_and_resume_reuses_cache(ws, tmp_path, capsys, monkeypatch):
    calls = {"n": 0}

    def quota_after_two(*a):
        if calls["n"] >= 2:
            raise QuotaExhausted("HTTP 429: daily limit")
        calls["n"] += 1
        return fake_judge(*a)
    with pytest.raises(QuotaExhausted):
        A.audit(ws, client=client(tmp_path, quota_after_two))
    t = Count(fake_judge)
    A.audit(ws, client=client(tmp_path, t))
    assert t.n == 3  # only the three paragraphs that were not judged before the stop


def test_same_file_duplicates_only_on_request(ws):
    paras = A.load_paragraphs(ws, "topics/core.md")
    assert all(d["a"].split("#")[0] != d["b"].split("#")[0] for d in A.duplicate_pairs(paras, 0.5, False))


def test_not_a_workspace(tmp_path):
    with pytest.raises(FileNotFoundError):
        A.audit(tmp_path, client=None)
