"""Source immutability guarantees."""
import os
import stat

import pytest

from opensomem.runtime import Runtime
from opensomem.source import SourceIntegrityError, SourceStore, sha256_text
from opensomem.workspace import file_hashes


def test_records_archived_verbatim(ws):
    recs = ws.source.records()
    assert list(recs) == ["D1:1", "D2:1"]
    r = recs["D1:1"]
    assert r.text == "Let's plan the reading group for Mar 18 at Riverside Library."
    assert r.observed == "2026-03-05" and r.sha256 == sha256_text(r.text)
    assert "## D1:1" in (ws.root / "source/D1.md").read_text()
    assert ws.source.verify(expected_digest=ws.load_state()["source_digest"]) == []


def test_source_files_are_read_only(ws):
    mode = os.stat(ws.root / "source/D1.md").st_mode
    assert not mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH)


def test_append_never_overwrites(ws):
    store = SourceStore(ws.root)
    # Pretend the manifest forgot session 2: appending must refuse to clobber D2.md.
    lines = (ws.root / "source/manifest.jsonl").read_text().splitlines()
    (ws.root / "source/manifest.jsonl").write_text("\n".join(l for l in lines if '"D2:' not in l and "D2.md" not in l) + "\n")
    with pytest.raises(SourceIntegrityError):
        store.append_session([{"speaker": "u", "text": "x"}])


def test_writer_cannot_edit_source(ws):
    before = file_hashes(ws.root, "source")
    for edit in ({"op": "write_file", "path": "source/D1.md", "content": "rewritten"},
                 {"op": "write_file", "path": "topics/../source/D1.md", "content": "rewritten"},
                 {"op": "delete_file", "path": "source/D1.md"},
                 {"op": "move_file", "from": "source/D1.md", "to": "topics/d1.md"}):
        res = Runtime(ws).commit([edit])
        assert not res.accepted and "paths" in {e.rule for e in res.errors}
    assert file_hashes(ws.root, "source") == before


def test_tamper_is_detected(ws):
    p = ws.root / "source/D2.md"
    os.chmod(p, 0o644)
    p.write_text(p.read_text().replace("Community", "Civic"))
    assert any("modified" in e for e in ws.source.verify())
    # ...and the runtime refuses every commit until Source is restored.
    res = Runtime(ws).commit([])
    assert not res.accepted and {e.rule for e in res.errors} == {"source_unchanged"}


def test_accepted_commits_leave_source_bytes_identical(ws):
    before = file_hashes(ws.root, "source")
    res = Runtime(ws).commit([{"op": "upsert_paragraph", "path": "topics/a.md", "text": "Fact.[^a]",
                               "footnotes": {"a": "Sources: D1:1"}}])
    assert res.accepted
    assert file_hashes(ws.root, "source") == before
