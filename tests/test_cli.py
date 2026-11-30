import json
import shutil
from pathlib import Path

import pytest

from somem.cli import build_parser, main
from somem.config import load_config

EX = Path(__file__).resolve().parent.parent / "examples" / "reading_group"


@pytest.fixture
def demo_ws(tmp_path):
    ws = tmp_path / "memory"
    ws.mkdir()
    for f in ("somem.toml", "writer_replay.json", "reader_replay.json"):
        shutil.copy(EX / f, ws / f)
    return ws


def test_full_cli_flow(demo_ws, capsys):
    w = ["-w", str(demo_ws)]
    assert main(w + ["ingest", str(EX / "session1.json"), str(EX / "session2.json")]) == 0
    out = capsys.readouterr().out
    assert "session D1 archived as D1:1, D1:2" in out and "session D2 archived" in out

    assert main(w + ["inspect"]) == 0
    assert "topics/" in capsys.readouterr().out
    assert main(w + ["inspect", "topics/events.md"]) == 0
    assert "Community Center" in capsys.readouterr().out
    assert main(w + ["inspect", "--graph", "0caf5cdf"]) == 0
    assert "sources: D1:1, D2:1" in capsys.readouterr().out
    assert main(w + ["validate"]) == 0
    assert capsys.readouterr().out.strip().endswith("OK")
    assert main(w + ["rebuild"]) == 0
    capsys.readouterr()

    assert main(w + ["ask", "When and where is the meeting, and why did it move?", "--trace"]) == 0
    cap = capsys.readouterr()
    assert "March 18" in cap.out and "Community Center" in cap.out and "repair" in cap.out
    assert "bm25_search" in cap.err


def test_inspect_rejects_escape(demo_ws):
    main(["-w", str(demo_ws), "init"])
    with pytest.raises(Exception):
        main(["-w", str(demo_ws), "inspect", "../../etc/passwd"])


def test_reorganize_nothing_changed(demo_ws, capsys):
    main(["-w", str(demo_ws), "init"])
    # Empty workspace snapshot == current: no LLM call needed.
    from somem.workspace import Workspace, file_hashes
    ws = Workspace(demo_ws)
    st = ws.load_state(); st["reorg_snapshot"] = file_hashes(ws.root, "topics"); ws.save_state(st)
    assert main(["-w", str(demo_ws), "reorganize"]) == 0
    assert "nothing_changed" in capsys.readouterr().out


def test_model_overrides(demo_ws):
    args = build_parser().parse_args(["-w", str(demo_ws), "--writer-model", "openai/gpt-4o",
                                      "--reader-model", "local/llama3.1", "ask", "q"])
    from somem.cli import _config
    cfg = _config(args)
    assert (cfg.writer.llm.provider, cfg.writer.llm.model) == ("openai", "gpt-4o")
    assert (cfg.reader.llm.provider, cfg.reader.llm.model) == ("local", "llama3.1")


def test_validate_detects_tampering(demo_ws, capsys):
    w = ["-w", str(demo_ws)]
    main(w + ["ingest", str(EX / "session1.json")])
    capsys.readouterr()
    f = demo_ws / "topics/events.md"
    f.write_text(f.read_text().replace("D1:1", "D7:1"))
    assert main(w + ["validate"]) == 1
    assert "D7:1 does not exist" in capsys.readouterr().out


def test_plain_text_session_format(tmp_path):
    from somem.system import load_session_file
    p = tmp_path / "s.txt"
    p.write_text("Date: 2026-03-05\nuser: Plan the reading group.\nassistant: Sure.\n  continued line\n")
    msgs, date = load_session_file(p)
    assert date == "2026-03-05" and [m["speaker"] for m in msgs] == ["user", "assistant"]
    assert msgs[1]["text"].endswith("continued line")
