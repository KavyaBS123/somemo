"""Offline tests for the LoCoMo evaluation harness (eval/). No network: every model is a fake transport."""
import csv
import io
import json
import re
import urllib.error

import pytest

from eval.config import load_eval_config
from eval.harness import ConfigMismatch, Harness
from eval.judge import judge_prompt, parse_answer, parse_label
from eval.llmcache import EvalLLMClient
from eval.locomo import load_locomo, parse_locomo_datetime, select_questions
from eval.report import write_outputs
from eval.stats import bootstrap_mean, paired_bootstrap_diff
from eval.transport import HTTPTransport, QuotaExhausted, classify_http_error
from opensomem.config import LLMConfig
from opensomem.llm import LLMError, RetryableError
from opensomem.search import HashingEmbedder

PATTERNS = load_eval_config().quota.fatal_patterns

# A tiny synthetic sample in LoCoMo's on-disk format (not real LoCoMo data).
FIXTURE = [{
    "sample_id": "conv-x",
    "conversation": {
        "speaker_a": "Ann", "speaker_b": "Bob",
        "session_1_date_time": "1:56 pm on 8 May, 2023",
        "session_1": [{"speaker": "Ann", "dia_id": "D1:1", "text": "I adopted a dog named Biscuit."},
                      {"speaker": "Bob", "dia_id": "D1:2", "text": "Nice!", "img_url": ["u"],
                       "blip_caption": "a photo of a puppy"}],
        "session_2_date_time": "10:04 am on 12 June, 2023",
        "session_2": [{"speaker": "Ann", "dia_id": "D2:1", "text": "I moved to Lisbon last week."},
                      {"speaker": "Bob", "dia_id": "D2:2", "text": "How do you like it?"}],
        "session_3_date_time": "12:30 am on 3 July, 2023",
        "session_3": [{"speaker": "Bob", "dia_id": "D3:1", "text": "I started learning the cello."}],
    },
    "qa": [
        {"question": "What is the name of Ann's dog?", "answer": "Biscuit", "evidence": ["D1:1"], "category": 4},
        {"question": "Where did Ann move?", "answer": "Lisbon", "evidence": ["D2:1"], "category": 1},
        {"question": "Which year did Ann adopt a dog?", "answer": 2023, "evidence": ["D1:1"], "category": 2},
        {"question": "What color is Bob's car?", "answer": "red", "evidence": [], "category": 3},
        {"question": "Adversarial?", "adversarial_answer": "x", "evidence": [], "category": 5},
    ],
}]


# ---------------------------------------------------------------- fake models

def _reply(text, tin=100, tout=10):
    return {"choices": [{"message": {"content": text}}], "usage": {"prompt_tokens": tin, "completion_tokens": tout}}


def fake_llm(url, headers, body, timeout):
    msgs = body["messages"]
    system = msgs[0]["content"] if msgs[0]["role"] == "system" else ""
    first_user = next(m["content"] for m in msgs if m["role"] == "user")
    last = msgs[-1]["content"]
    if not system and first_user.startswith("Your task is to label"):           # LoCoMo judge
        gold = re.findall(r"Gold answer:(.*)", first_user)[-1].strip()   # [0] is the prompt's example
        gen = re.findall(r"Generated answer:(.*)", first_user)[-1].strip()
        return _reply(json.dumps({"label": "CORRECT" if gold.lower() in gen.lower() else "WRONG"}))
    if system.startswith("You check citations"):
        return _reply('{"reason": "ok", "supported": true}')
    if system.startswith("You answer a question"):                               # baselines
        recs = first_user.split("# Question")[0]
        for word in ("Biscuit", "Lisbon", "2023"):
            q = first_user.split("# Question")[1]
            if word.lower() in recs.lower() and (("dog" in q and word != "Lisbon") or ("move" in q and word == "Lisbon")):
                return _reply(json.dumps({"answer": word}))
        return _reply('{"answer": "unknown"}')
    if "You are the **Writer**" in system:
        m = re.search(r"# New session D(\d+)\n\[D\d+:1\] (\w+) \(observed ([\d-]+)[^)]*\): (.*)", first_user)
        if not m:
            return _reply('{"rationale": "nothing to do", "edits": []}')
        n, _, date, text = m.groups()
        edits = [{"op": "upsert_paragraph", "path": "topics/people.md", "after_heading": "People",
                  "text": f"{text}[^a]", "footnotes": {"a": f"Time: {date}; Sources: D{n}:1"}}]
        if n == "1":   # deliberately duplicate one fact into Core
            edits.append({"op": "upsert_paragraph", "path": "topics/core.md", "after_heading": "Core",
                          "text": f"{text}[^a]", "footnotes": {"a": f"Time: {date}; Sources: D{n}:1"}})
        return _reply(json.dumps({"rationale": "record", "edits": edits}))
    if "You are the **Reader**" in system:
        q = first_user.split("\n")[1]
        if len(msgs) <= 2:
            return _reply(json.dumps({"tool": "bm25_search", "args": {"query": q}}))
        hits = json.loads(last.split("\n", 1)[1])
        return _reply(json.dumps({"answer": hits[0]["text"] if hits else "unknown", "evidence": []}))
    raise AssertionError(f"unexpected call: {system[:80]!r}")


EMBED_BODIES = []


def fake_embed(url, headers, body, timeout):
    EMBED_BODIES.append(body)
    emb = HashingEmbedder(64)
    return {"data": [{"index": i, "embedding": v} for i, v in enumerate(emb.embed(body["input"]))]}


class Counting:
    def __init__(self, inner, fail_after=None):
        self.inner, self.fail_after, self.calls = inner, fail_after, 0

    def __call__(self, *a):
        if self.fail_after is not None and self.calls >= self.fail_after:
            raise QuotaExhausted("HTTP 429: daily quota exceeded (test)")
        self.calls += 1
        return self.inner(*a)


def make_cfg(tmp_path, **over):
    data = tmp_path / "locomo.json"
    data.parent.mkdir(parents=True, exist_ok=True)
    data.write_text(json.dumps(FIXTURE))
    d = {"run": {"data": str(data), "conversations": ["conv-x"], "cache_dir": str(tmp_path / "cache")},
         "writer": {"model": "w"}, "reader": {"model": "r"}, "judge": {"model": "j"},
         "embedding": {"model": "e"}, "report": {"bootstrap_samples": 200}}
    for k, v in over.items():
        d.setdefault(k, {}).update(v)
    return load_eval_config(data=d)


@pytest.fixture(autouse=True)
def _key(monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", "test")


def run(cfg, run_dir, llm=fake_llm, **kw):
    h = Harness(cfg, run_dir, llm_transport=llm, embed_transport=fake_embed, sleep=lambda s: None,
                log=lambda m: None, **kw)
    h.run()
    return h


def read_csv(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


# ---------------------------------------------------------------- loader

def test_parse_locomo_datetime():
    assert parse_locomo_datetime("1:56 pm on 8 May, 2023") == "2023-05-08T13:56"
    assert parse_locomo_datetime("12:30 am on 3 July, 2023") == "2023-07-03T00:30"
    assert parse_locomo_datetime("12:04 pm on 19 January, 2024") == "2024-01-19T12:04"
    with pytest.raises(ValueError):
        parse_locomo_datetime("yesterday")


def test_loader_filters_categories_and_normalizes(tmp_path):
    cfg = make_cfg(tmp_path)
    (conv,) = load_locomo(cfg.run.data, ["conv-x"], [1, 2, 3, 4])
    assert [q.category for q in conv.questions] == [4, 1, 2, 3]
    assert conv.questions[2].answer == "2023" and conv.questions[0].qid == "conv-x#q0"
    assert conv.sessions[0].turns[1].text == "Nice! [shares an image: a photo of a puppy]"
    assert conv.sessions[1].date == "2023-06-12"
    assert [q.category for q in select_questions(conv, 1)] == [4, 1, 2, 3]
    with pytest.raises(ValueError, match="unknown LoCoMo sample_id"):
        load_locomo(cfg.run.data, ["conv-nope"], [1])


# ---------------------------------------------------------------- quota / transport

@pytest.mark.parametrize("code,body,headers,kind", [
    (429, '{"error": "Daily request limit reached"}', {}, QuotaExhausted),
    (429, "You exceeded your current quota", {}, QuotaExhausted),
    (429, "Too many requests", {"Retry-After": "86400"}, QuotaExhausted),
    (429, "Too many requests", {"Retry-After": "5"}, RetryableError),
    # Gemini free tier: same RESOURCE_EXHAUSTED wording for per-minute and per-day limits; the quota ID differs.
    (429, '{"error": {"status": "RESOURCE_EXHAUSTED", "message": "You exceeded your current quota", "details": '
          '[{"violations": [{"quotaId": "GenerateRequestsPerMinutePerProjectPerModel-FreeTier"}]}]}}', {}, RetryableError),
    (429, '{"error": {"status": "RESOURCE_EXHAUSTED", "message": "You exceeded your current quota", "details": '
          '[{"violations": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]}]}}', {}, QuotaExhausted),
    (429, '{"error": {"status": "RESOURCE_EXHAUSTED"}}', {}, QuotaExhausted),
    (402, "payment required", {}, QuotaExhausted),
    (503, "overloaded", {}, RetryableError),
    (400, "bad request", {}, LLMError),
])
def test_classify_http_error(code, body, headers, kind):
    err = classify_http_error(code, body, headers, fatal_patterns=PATTERNS, max_retry_after_s=600)
    assert type(err) is kind


def test_http_transport_raises_quota_from_http_error():
    def opener(req, timeout):
        raise urllib.error.HTTPError(req.full_url, 429, "x", {"content-type": "json"},
                                     io.BytesIO(b'{"message": "requests per day exceeded"}'))
    t = HTTPTransport(fatal_patterns=PATTERNS, opener=opener)
    with pytest.raises(QuotaExhausted, match="per day"):
        t("http://x", {}, {}, 1)
    assert t.requests == 1


def test_quota_fails_immediately_without_retry(tmp_path):
    calls, sleeps = [], []

    def transport(*a):
        calls.append(1)
        raise QuotaExhausted("HTTP 429: daily")
    c = EvalLLMClient(LLMConfig(provider="openai", model="m", api_key_env="NVIDIA_API_KEY", max_retries=5),
                      cache_dir=tmp_path, role="reader", transport=transport, sleep=sleeps.append)
    with pytest.raises(QuotaExhausted):
        c.complete("s", [{"role": "user", "content": "q"}])
    assert len(calls) == 1 and sleeps == []
    assert not list(tmp_path.rglob("*.json")), "failures are never cached"


def test_persistent_cache_replays_original_tokens_and_latency(tmp_path):
    cfg = LLMConfig(provider="openai", model="m", api_key_env="NVIDIA_API_KEY")
    a = EvalLLMClient(cfg, cache_dir=tmp_path, role="r", transport=lambda *x: _reply("hi", 123, 7))
    assert a.complete("s", [{"role": "user", "content": "q"}]) == "hi"

    def boom(*x):
        raise AssertionError("cache miss")
    b = EvalLLMClient(LLMConfig(provider="openai", model="m", api_key_env="NVIDIA_API_KEY"), cache_dir=tmp_path,
                      role="r", transport=boom)
    assert b.complete("s", [{"role": "user", "content": "q"}]) == "hi"
    st = b.since(0)
    assert (st.requests, st.cache_hits, st.input_tokens, st.output_tokens) == (1, 1, 123, 7)
    assert st.latency_s == a.since(0).latency_s


# ---------------------------------------------------------------- judge / stats

def test_judge_prompt_and_label_parsing():
    p = judge_prompt("Q?", "Gold", "Gen")
    assert "Question:Q?\nGold answer:Gold\nGenerated answer:Gen" in p
    assert "{" not in p.replace('{"', "")  # every placeholder filled
    assert parse_label('Reasoning... {"label": "CORRECT"}') == "CORRECT"
    assert parse_label("The answer is wrong.\nWRONG") == "WRONG"
    assert parse_label("<think>maybe CORRECT maybe WRONG</think>{\"label\": \"WRONG\"}") == "WRONG"
    assert parse_label("INCORRECT") == "UNPARSED"
    assert parse_label("CORRECT or WRONG") == "UNPARSED"
    assert parse_answer('<think>x</think>{"answer": "Lisbon"}') == "Lisbon"
    assert parse_answer("Just text") == "Just text"


def test_bootstrap_is_deterministic_and_bounded():
    vals = [1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0]
    r1 = bootstrap_mean(vals, samples=2000, seed=7, ci=0.95)
    assert r1 == bootstrap_mean(vals, samples=2000, seed=7, ci=0.95)
    assert r1[0] == pytest.approx(0.625) and 0.0 <= r1[1] <= r1[0] <= r1[2] <= 1.0
    assert bootstrap_mean([1.0] * 5, samples=100, seed=1, ci=0.95) == (1.0, 1.0, 1.0)
    assert bootstrap_mean([], samples=100, seed=1, ci=0.95) is None
    assert paired_bootstrap_diff([1, 1, 0], [0, 1, 0], samples=500, seed=1, ci=0.95)[0] == pytest.approx(1 / 3)


# ---------------------------------------------------------------- end to end

def test_end_to_end_all_systems(tmp_path):
    EMBED_BODIES.clear()
    cfg = make_cfg(tmp_path)
    run(cfg, tmp_path / "run")
    rows = read_csv(tmp_path / "run/results.csv")
    assert len(rows) == 4 * 5
    assert {r["status"] for r in rows} == {"ok"}
    by = {(r["system"], r["qid"]): r for r in rows}
    assert by[("full_context", "conv-x#q0")]["label"] == "CORRECT"
    assert by[("full_context", "conv-x#q3")]["label"] == "WRONG"      # not in the conversation
    assert by[("bm25_rag", "conv-x#q0")]["retrieved"]                 # retrieved Source IDs are logged
    assert int(by[("somem", "conv-x#q0")]["requests"]) == 2           # tool call + answer
    assert int(by[("full_context", "conv-x#q0")]["input_tokens"]) == 100
    assert any(b.get("input_type") == "query" for b in EMBED_BODIES)
    assert any(b.get("input_type") == "passage" for b in EMBED_BODIES)

    w = read_csv(tmp_path / "run/writer_metrics.csv")[0]
    assert w["build_status"] == "complete" and w["sessions_accepted"] == "3"
    assert w["rejection_rate"] == "0.0" and w["proposals"] == "3"
    assert w["core_paragraphs"] == "1" and w["core_dup_topic"] == "1"
    assert w["cited_statements"] == "4" and w["wrong_citation_rate"] == "0.0"

    report = (tmp_path / "run/report.md").read_text()
    assert "nan" not in report.lower() and "## Paired comparison against `somem`" in report
    summary = read_csv(tmp_path / "run/summary.csv")
    overall = {r["system"]: r for r in summary if r["category"] == "all"}
    assert overall["full_context"]["n_judged"] == "4" and float(overall["full_context"]["accuracy"]) == 0.5

    # The Topic-masked workspace has the same Source and no Topic paragraphs.
    masked = tmp_path / "run/workspaces/conv-x/source_only/mem"
    assert (masked / "topics/core.md").read_text() == "# Core\n" and not (masked / "topics/people.md").exists()
    full = tmp_path / "run/workspaces/conv-x/somem/mem"
    assert (masked / "source/D2.md").read_text() == (full / "source/D2.md").read_text()


def test_rerun_makes_no_new_calls(tmp_path):
    cfg = make_cfg(tmp_path)
    run(cfg, tmp_path / "run1")
    llm = Counting(fake_llm)
    run(cfg, tmp_path / "run2", llm=llm)     # new run dir, same persistent cache
    assert llm.calls == 0
    a = read_csv(tmp_path / "run1/results.csv")
    b = read_csv(tmp_path / "run2/results.csv")
    # Identical answers, labels, tokens and latencies; only the network counters differ (all cached now).
    strip = lambda rows: [{k: v for k, v in r.items() if k not in ("cache_hits", "embed_requests")} for r in rows]
    assert strip(a) == strip(b)
    assert all(r["embed_requests"] in ("", "0") for r in b)


# Network-call indices in this fixture's clean run: <28 baselines + Topic-masked Reader, 28-30 SoMem Writer
# (sessions 1-3), 31-38 SoMem answers, 39-41 citation checks.
@pytest.mark.parametrize("fail_after", [3, 25, 29, 30, 33, 40])
def test_quota_stop_then_resume_repeats_no_call(tmp_path, fail_after):
    clean = Counting(fake_llm)
    run(make_cfg(tmp_path / "a"), tmp_path / "a/run", llm=clean)

    cfg = make_cfg(tmp_path / "b")
    first = Counting(fake_llm, fail_after=fail_after)
    with pytest.raises(QuotaExhausted):
        run(cfg, tmp_path / "b/run", llm=first)
    partial = read_csv(tmp_path / "b/run/results.csv")             # outputs are written even when stopping
    assert (tmp_path / "b/run/report.md").exists()
    if fail_after < 39:
        assert any(r["status"] == "missing" for r in partial)
    if 28 <= fail_after <= 30:                                     # stopped mid-build: resumes from a snapshot
        state = json.loads((tmp_path / "b/run/workspaces/conv-x/somem/mem/.somem/eval_build.json").read_text())
        assert not state["complete"]

    second = Counting(fake_llm)
    run(cfg, tmp_path / "b/run", llm=second)
    assert first.calls + second.calls == clean.calls               # nothing paid for twice
    keep = ("system", "qid", "status", "label", "answer", "input_tokens", "output_tokens", "requests")
    pick = lambda p: [{k: r[k] for k in keep} for r in read_csv(p)]
    assert pick(tmp_path / "b/run/results.csv") == pick(tmp_path / "a/run/results.csv")


def test_changed_config_refuses_to_resume(tmp_path):
    cfg = make_cfg(tmp_path, run={"systems": ["full_context"]})
    run(cfg, tmp_path / "run")
    changed = make_cfg(tmp_path, run={"systems": ["full_context"]}, rag={"top_k": 3})
    with pytest.raises(ConfigMismatch):
        run(changed, tmp_path / "run")
    more = make_cfg(tmp_path, run={"systems": ["full_context", "bm25_rag"]})   # adding work is fine
    run(more, tmp_path / "run")


def test_report_with_no_results_fabricates_nothing(tmp_path):
    cfg = make_cfg(tmp_path)
    convs = load_locomo(cfg.run.data, ["conv-x"], [1, 2, 3, 4])
    (tmp_path / "run").mkdir()
    write_outputs(tmp_path / "run", cfg, convs)
    rows = read_csv(tmp_path / "run/results.csv")
    assert {r["status"] for r in rows} == {"missing"} and all(r["correct"] == "" for r in rows)
    summary = read_csv(tmp_path / "run/summary.csv")
    assert all(r["accuracy"] == "" and r["n_judged"] == "0" for r in summary)
    report = (tmp_path / "run/report.md").read_text()
    table = report.split("## Accuracy")[1].split("##")[0]
    assert not re.search(r"\|\s*\d+\.\d", table), "no accuracy numbers without data"
    assert "not started" in report


def test_unparsed_judgments_are_excluded_and_counted(tmp_path):
    def judge_mumbles(url, headers, body, timeout):
        if body["messages"][0]["content"].startswith("Your task is to label"):
            return _reply("hmm, hard to say")
        return fake_llm(url, headers, body, timeout)
    cfg = make_cfg(tmp_path, run={"systems": ["full_context"]})
    run(cfg, tmp_path / "run", llm=judge_mumbles)
    s = [r for r in read_csv(tmp_path / "run/summary.csv") if r["category"] == "all"][0]
    assert s["n_unparsed"] == "4" and s["n_judged"] == "0" and s["accuracy"] == ""
    assert "4 unparsed judgments" in (tmp_path / "run/report.md").read_text()


def test_tool_provider_errors_propagate(tmp_path):
    """A quota error inside a Reader tool (embeddings) must stop the run, not become a tool observation."""
    def embed_quota(*a):
        raise QuotaExhausted("HTTP 429: daily embeddings quota")
    cfg = make_cfg(tmp_path, run={"systems": ["dense_rag"]})
    h = Harness(cfg, tmp_path / "run", llm_transport=fake_llm, embed_transport=embed_quota,
                sleep=lambda s: None, log=lambda m: None)
    with pytest.raises(QuotaExhausted):
        h.run()
