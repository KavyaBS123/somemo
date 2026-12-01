import json

import pytest

from opensomem.config import LLMConfig
from opensomem.llm import LLMClient, LLMError, RetryableError, build_request, parse_response


@pytest.fixture(autouse=True)
def keys(monkeypatch):
    for k in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.setenv(k, "test-key")


REPLIES = {
    "anthropic": {"content": [{"type": "text", "text": "hi"}], "usage": {"input_tokens": 10, "output_tokens": 2}},
    "openai": {"choices": [{"message": {"content": "hi"}}], "usage": {"prompt_tokens": 10, "completion_tokens": 2}},
    "local": {"choices": [{"message": {"content": "hi"}}], "usage": {"prompt_tokens": 10, "completion_tokens": 2}},
    "gemini": {"candidates": [{"content": {"parts": [{"text": "hi"}]}}],
               "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 2}},
}


@pytest.mark.parametrize("provider", list(REPLIES))
def test_providers_roundtrip(provider):
    seen = {}

    def transport(url, headers, body, timeout):
        seen.update(url=url, headers=headers, body=body)
        return REPLIES[provider]
    c = LLMClient(LLMConfig(provider=provider, model="m"), transport=transport,
                  pricing={"m": {"input": 1.0, "output": 2.0}})
    assert c.complete("sys", [{"role": "user", "content": "q"}]) == "hi"
    assert c.usage.input_tokens == 10 and c.usage.output_tokens == 2
    assert c.usage.cost_usd == pytest.approx(10 / 1e6 + 4 / 1e6)
    assert "sys" in json.dumps(seen["body"])


def test_local_needs_no_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY")
    url, headers, body = build_request(LLMConfig(provider="local", model="llama3"), "s", [], 0)
    assert url == "http://localhost:11434/v1/chat/completions" and headers == {}


def test_missing_key_errors(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    with pytest.raises(LLMError):
        build_request(LLMConfig(provider="anthropic"), "s", [], 0)


def test_retries_then_succeeds():
    calls, sleeps = [], []

    def transport(*a):
        calls.append(1)
        if len(calls) < 3:
            raise RetryableError("HTTP 429")
        return REPLIES["anthropic"]
    c = LLMClient(LLMConfig(provider="anthropic"), transport=transport, sleep=sleeps.append)
    assert c.complete("s", [{"role": "user", "content": "q"}]) == "hi"
    assert len(calls) == 3 and sleeps == [2, 4]


def test_gives_up_after_max_retries():
    def transport(*a):
        raise RetryableError("HTTP 503")
    c = LLMClient(LLMConfig(provider="anthropic", max_retries=2), transport=transport, sleep=lambda s: None)
    with pytest.raises(LLMError, match="giving up"):
        c.complete("s", [{"role": "user", "content": "q"}])


def test_disk_cache(tmp_path):
    calls = []

    def transport(*a):
        calls.append(1)
        return REPLIES["openai"]
    for _ in range(2):
        c = LLMClient(LLMConfig(provider="openai"), transport=transport, cache_dir=tmp_path)
        assert c.complete("s", [{"role": "user", "content": "q"}]) == "hi"
    assert len(calls) == 1 and c.usage.cache_hits == 1


def test_scripted():
    c = LLMClient(LLMConfig(provider="scripted"), script=["a", "b"])
    assert [c.complete("s", []), c.complete("s", [])] == ["a", "b"]
    with pytest.raises(LLMError):
        c.complete("s", [])
