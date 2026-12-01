"""Staged edits, atomic install and rollback."""
import json

from opensomem.runtime import Runtime
from opensomem.workspace import file_hashes, load_topics

from conftest import VALID_EVENTS, VALID_PLACES


def snapshot(ws):
    return {d: file_hashes(ws.root, d) for d in ("source", "topics", "timeline", "views")} | {
        "units": (ws.meta / "units.json").read_text()}


def test_accepted_commit_installs(ws):
    res = Runtime(ws).commit([{"op": "write_file", "path": "topics/events.md", "content": VALID_EVENTS},
                              {"op": "write_file", "path": "topics/places.md", "content": VALID_PLACES}])
    assert res.accepted, res.error_text()
    assert (ws.root / "topics/events.md").read_text() == VALID_EVENTS
    assert (ws.root / "timeline/2026/03/18.md").exists()
    assert not list((ws.meta / "stage").iterdir()), "stage dir cleaned up"


def test_rejected_commit_leaves_state_unchanged(ws):
    before = snapshot(ws)
    bad = VALID_PLACES.replace("D2:1", "D7:7")
    res = Runtime(ws).commit([{"op": "write_file", "path": "topics/places.md", "content": bad}])
    assert not res.accepted
    assert {e.rule for e in res.errors} == {"source_refs"}
    assert snapshot(ws) == before
    assert not list((ws.meta / "stage").iterdir())
    log = [json.loads(l) for l in (ws.meta / "logs/writer.jsonl").read_text().splitlines()]
    assert log[-1]["event"] == "reject" and "D7:7" in log[-1]["errors"][0]


def test_partial_failure_rolls_back_everything(ws):
    """A valid op followed by an invalid op: nothing from the proposal is installed."""
    before = snapshot(ws)
    res = Runtime(ws).commit([
        {"op": "write_file", "path": "topics/places.md", "content": VALID_PLACES},
        {"op": "delete_paragraph", "id": "deadbeef"},
    ])
    assert not res.accepted and res.errors[0].rule == "proposal"
    assert snapshot(ws) == before


def test_path_escape_never_touches_disk(ws, tmp_path):
    res = Runtime(ws).commit([{"op": "write_file", "path": "../../evil.md", "content": "x"}])
    assert not res.accepted and {e.rule for e in res.errors} == {"paths"}
    assert not (tmp_path / "evil.md").exists() and not (ws.root.parent / "evil.md").exists()


def test_interrupted_install_is_rolled_back(ws):
    rt = Runtime(ws)
    assert rt.commit([{"op": "write_file", "path": "topics/places.md", "content": VALID_PLACES}]).accepted
    before = snapshot(ws)
    st = ws.stage()
    (st.root / "topics/places.md").write_text("garbage")
    # Simulate a crash after moving live topics out but before moving the stage in.
    (ws.meta / "install.json").write_text(json.dumps({"stage": str(st.dir)}))
    import os
    os.replace(ws.root / "topics", st.dir / "old_topics")
    assert not (ws.root / "topics").exists()
    ws.recover()
    assert snapshot(ws) == before
    st.discard()


def test_paragraph_ops_and_link_repair(ws):
    rt = Runtime(ws)
    assert rt.commit([{"op": "write_file", "path": "topics/events.md", "content": VALID_EVENTS},
                      {"op": "write_file", "path": "topics/places.md", "content": VALID_PLACES}]).accepted
    # Moving the file that a link points into: link path is repaired on install.
    res = rt.commit([{"op": "move_file", "from": "topics/places.md", "to": "topics/venues/places.md"}])
    assert res.accepted, res.error_text()
    assert "(venues/places.md#^7c91e2ab)" in (ws.root / "topics/events.md").read_text()
    # Upsert a new paragraph without an ID: runtime assigns one.
    res = rt.commit([{"op": "upsert_paragraph", "path": "topics/events.md", "after_heading": "Reading group",
                      "text": "Bring the book list.[^a]", "footnotes": {"a": {"time": "2026-03-05", "sources": ["D1:1"]}}}])
    assert res.accepted, res.error_text()
    new = res.assigned_ids[0]
    doc = load_topics(ws.root)["topics/events.md"]
    assert [b.pid for b in doc.paragraphs()] == ["4a8b10cd", "1b2c3d4e", new]
    # Merge two paragraphs: links to the merged-away ID are redirected.
    res = rt.commit([{"op": "merge_paragraphs", "ids": ["7c91e2ab", new],
                      "text": "Community Center hosts the group; bring the book list.[^x]",
                      "footnotes": {"x": "Sources: D1:1, D2:1"}}])
    assert res.accepted, res.error_text()
    assert new not in json.loads((ws.meta / "units.json").read_text())["units"]
    # Move paragraph to another file carries its footnotes.
    res = rt.commit([{"op": "move_paragraph", "id": "7c91e2ab", "to": "topics/events.md"}])
    assert res.accepted, res.error_text()
    text = (ws.root / "topics/events.md").read_text()
    assert "Sources: D1:1, D2:1" in text and "(#^7c91e2ab)" in text


def test_ids_are_deterministic(tmp_path):
    from conftest import make_ws
    ids = []
    for name in ("a", "b"):
        ws = make_ws(tmp_path / name)
        res = Runtime(ws).commit([{"op": "upsert_paragraph", "path": "topics/x.md", "text": "Hi.[^a]",
                                   "footnotes": {"a": "Sources: D1:1"}}], session=1)
        ids.append(res.assigned_ids)
    assert ids[0] == ids[1]
