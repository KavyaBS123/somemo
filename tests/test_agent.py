from opensomem.agent import Tool, extract_json, run_agent
from opensomem.config import LLMConfig
from opensomem.llm import LLMClient


def test_extract_json_variants():
    assert extract_json('{"a": 1}') == {"a": 1}
    assert extract_json('Sure!\n```json\n{"tool": "x", "args": {}}\n```') == {"tool": "x", "args": {}}
    assert extract_json('thinking {not json} then {"answer": "y"}') == {"answer": "y"}
    assert extract_json("no json") is None


def test_loop_calls_tools_and_finishes():
    calls = []
    tools = {"echo": Tool("echo", "echo", {"x": "str"}, lambda x: calls.append(x) or f"echo:{x}")}
    client = LLMClient(LLMConfig(provider="scripted"), script=[
        "garbage", '{"tool": "nope"}', '{"tool": "echo", "args": {"x": "hi"}}', '{"answer": "done"}'])
    res = run_agent(client, "sys", "q", tools, final_key="answer", max_turns=10)
    assert res.final == {"answer": "done"} and calls == ["hi"] and res.turns == 4
    assert "unknown tool" in res.trajectory[1]["observation"]


def test_turn_limit_forces_final():
    tools = {"t": Tool("t", "", {}, lambda: "ok")}
    client = LLMClient(LLMConfig(provider="scripted"), script=['{"tool": "t"}'] * 3 + ['{"answer": "forced"}'])
    res = run_agent(client, "s", "q", tools, final_key="answer", max_turns=3)
    assert res.final == {"answer": "forced"} and res.turns == 4


def test_turn_limit_exhausted():
    tools = {"t": Tool("t", "", {}, lambda: "ok")}
    client = LLMClient(LLMConfig(provider="scripted"), script=['{"tool": "t"}'] * 5)
    res = run_agent(client, "s", "q", tools, final_key="answer", max_turns=2)
    assert res.final is None and res.stopped == "turn_limit"
