"""Golden-file tests for derived views (Graph, Timeline, Recent, inventory).

Regenerate goldens after an intentional format change with:  UPDATE_GOLDEN=1 pytest tests/test_views.py
"""
import os
import shutil
from pathlib import Path

from opensomem.runtime import Runtime
from opensomem.views import build_timeline, recent_k, collect_units
from opensomem.workspace import load_topics

from conftest import VALID_EVENTS, VALID_PLACES

GOLDEN = Path(__file__).parent / "golden" / "views"

CORE = """# Core

Prefers meetings in the evening; see [reading group](events.md#^4a8b10cd).[^e1] ^c0c0c0c0

[^e1]: Time: 2026; Sources: D1:1
"""


def build(ws):
    rt = Runtime(ws)
    assert rt.commit([{"op": "write_file", "path": "topics/places.md", "content": VALID_PLACES}], session=1).accepted
    assert rt.commit([{"op": "write_file", "path": "topics/events.md", "content": VALID_EVENTS}], session=2).accepted
    assert rt.commit([{"op": "write_file", "path": "topics/core.md", "content": CORE}], session=2).accepted


def derived_files(root: Path) -> dict[str, str]:
    out = {}
    for d in ("timeline", "views"):
        for p in sorted((root / d).rglob("*")):
            if p.is_file():
                out[p.relative_to(root).as_posix()] = p.read_text()
    return out


def test_views_match_golden(ws):
    build(ws)
    got = derived_files(ws.root)
    if os.environ.get("UPDATE_GOLDEN"):
        shutil.rmtree(GOLDEN, ignore_errors=True)
        for rel, text in got.items():
            (GOLDEN / rel).parent.mkdir(parents=True, exist_ok=True)
            (GOLDEN / rel).write_text(text)
    want = {p.relative_to(GOLDEN).as_posix(): p.read_text() for p in sorted(GOLDEN.rglob("*")) if p.is_file()}
    assert sorted(got) == sorted(want)
    for rel in want:
        assert got[rel] == want[rel], rel


def test_views_are_deterministic(tmp_path):
    from conftest import make_ws
    a, b = make_ws(tmp_path / "a"), make_ws(tmp_path / "b")
    build(a), build(b)
    assert derived_files(a.root) == derived_files(b.root)


def test_timeline_precision_routing(ws):
    build(ws)
    files = build_timeline(load_topics(ws.root))
    assert set(files) == {"timeline/2026.md", "timeline/2026/03.md", "timeline/2026/03/18.md", "timeline/2026/03/12.md"}
    [e] = files["timeline/2026/03/18.md"]
    assert e["statement"] == "The reading group meets on March 18"
    assert e["sources"] == ["D1:1", "D2:1"] and e["origin"] == "topics/events.md#^4a8b10cd"
    assert (ws.root / "timeline/2026/03/18.md").read_text().startswith("# 2026-03-18\n")


def test_graph_edges_and_backlinks(ws):
    import json
    build(ws)
    g = json.loads((ws.root / "views/relations.json").read_text())
    assert sorted(g["edges"]) == [["1b2c3d4e", "7c91e2ab"], ["c0c0c0c0", "4a8b10cd"]]
    assert g["nodes"]["7c91e2ab"]["back"] == [{"id": "1b2c3d4e", "label": "the venue"}]


def test_recent_order(ws):
    build(ws)
    reg = ws.load_registry()
    items = recent_k(reg, collect_units(load_topics(ws.root)), 2)
    # places (session 1) first, then events, then core -> newest first
    assert [i["id"] for i in items] == ["c0c0c0c0", "1b2c3d4e"]
    assert recent_k(reg, collect_units(load_topics(ws.root)), 20)[-1]["id"] == "7c91e2ab"


def test_views_rebuilt_after_edit(ws):
    build(ws)
    rt = Runtime(ws)
    assert rt.commit([{"op": "delete_paragraph", "id": "1b2c3d4e"}]).accepted
    import json
    g = json.loads((ws.root / "views/relations.json").read_text())
    assert ["1b2c3d4e", "7c91e2ab"] not in g["edges"]
    assert "1b2c3d4e" not in (ws.root / "views/recent.md").read_text()
