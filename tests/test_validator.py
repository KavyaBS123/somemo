"""One failing case per validator rule (plus a passing baseline)."""
import os

import pytest

from opensomem.validator import validate

from conftest import VALID_EVENTS, VALID_PLACES


def run(ws, files: dict[str, str], *, touched=None, mutate=None):
    with ws.stage() as st:
        for rel, content in files.items():
            p = st.root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content)
        if mutate:
            mutate(st.root)
        state = ws.load_state()
        return validate(st.root, ws.cfg, live_source=ws.source, source_digest=state["source_digest"],
                        touched_paths=touched or [])


def rules(errors):
    return {e.rule for e in errors}


BASE = {"topics/events.md": VALID_EVENTS, "topics/places.md": VALID_PLACES}


def test_valid_workspace_passes(ws):
    assert run(ws, BASE) == []


# -- source_unchanged ---------------------------------------------------------
def test_source_file_tampered(ws):
    def tamper(root):
        p = root / "source/D1.md"
        os.chmod(p, 0o644)
        p.write_text(p.read_text().replace("Riverside", "Lakeside"))
    errs = run(ws, BASE, mutate=tamper)
    assert rules(errs) == {"source_unchanged"}


def test_source_manifest_tampered(ws):
    def tamper(root):
        p = root / "source/manifest.jsonl"
        p.write_text(p.read_text().replace("Riverside", "Lakeside"))
    assert "source_unchanged" in rules(run(ws, BASE, mutate=tamper))


def test_source_extra_file(ws):
    errs = run(ws, {**BASE, "source/D3.md": "# fake\n"})
    assert rules(errs) == {"source_unchanged"}


# -- source_refs ----------------------------------------------------------------
def test_unknown_source_reference(ws):
    bad = VALID_PLACES.replace("Sources: D2:1", "Sources: D9:4")
    errs = run(ws, {**BASE, "topics/places.md": bad})
    assert rules(errs) == {"source_refs"}


def test_malformed_source_reference(ws):
    bad = VALID_PLACES.replace("Sources: D2:1", "Sources: session2")
    assert "source_refs" in rules(run(ws, {**BASE, "topics/places.md": bad}))


# -- links ----------------------------------------------------------------------
def test_link_to_unknown_paragraph(ws):
    bad = VALID_EVENTS.replace("places.md#^7c91e2ab", "places.md#^deadbeef")
    assert rules(run(ws, {**BASE, "topics/events.md": bad})) == {"links"}


def test_link_with_wrong_path(ws):
    bad = VALID_EVENTS.replace("places.md#^7c91e2ab", "other.md#^7c91e2ab")
    assert rules(run(ws, {**BASE, "topics/events.md": bad})) == {"links"}


# -- paragraph_contract -----------------------------------------------------------
def test_duplicate_paragraph_id(ws):
    bad = VALID_PLACES.replace("^7c91e2ab", "^4a8b10cd")
    errs = run(ws, {**BASE, "topics/places.md": bad})
    assert "paragraph_contract" in rules(errs)
    assert any("duplicate paragraph ID" in e.message for e in errs)


def test_missing_paragraph_id(ws):
    bad = VALID_PLACES.replace(" ^7c91e2ab", "")
    errs = run(ws, {"topics/places.md": bad})
    assert rules(errs) == {"paragraph_contract"}


def test_malformed_paragraph_id(ws):
    bad = VALID_PLACES.replace("^7c91e2ab", "^XYZ")
    assert rules(run(ws, {"topics/places.md": bad})) == {"paragraph_contract"}


def test_undefined_footnote(ws):
    bad = VALID_PLACES.replace("repair.[^e1]", "repair.[^e1][^e9]")
    assert rules(run(ws, {"topics/places.md": bad})) == {"paragraph_contract"}


def test_malformed_footnote_definition(ws):
    bad = VALID_PLACES.replace("[^e1]: Time: 2026-03; Sources: D2:1", "[^e1]: from the chat")
    assert rules(run(ws, {"topics/places.md": bad})) == {"paragraph_contract"}


def test_paragraph_without_evidence(ws):
    bad = VALID_PLACES.replace("repair.[^e1] ^7c91e2ab", "repair. ^7c91e2ab").replace("[^e1]: Time: 2026-03; Sources: D2:1\n", "")
    assert rules(run(ws, {"topics/places.md": bad})) == {"paragraph_contract"}


# -- time -----------------------------------------------------------------------
def test_invalid_time(ws):
    bad = VALID_PLACES.replace("Time: 2026-03;", "Time: 2026-02-30;")
    assert rules(run(ws, {"topics/places.md": bad})) == {"time"}


def test_time_not_iso(ws):
    bad = VALID_PLACES.replace("Time: 2026-03;", "Time: March 2026;")
    assert rules(run(ws, {"topics/places.md": bad})) == {"time"}


def test_disallowed_precision(ws):
    ws.cfg.validation.allowed_precisions = ["day"]
    assert rules(run(ws, {"topics/places.md": VALID_PLACES})) == {"time"}


# -- paths ----------------------------------------------------------------------
@pytest.mark.parametrize("path", ["../escape.md", "/etc/passwd.md", "topics/../source/D1.md",
                                  "source/D1.md", "topics/x.txt", "topics/.hidden.md"])
def test_bad_touched_paths(ws, path):
    assert "paths" in rules(run(ws, {}, touched=[path]))


def test_symlink_in_topics(ws, tmp_path):
    outside = tmp_path / "outside.md"
    outside.write_text("x")
    errs = run(ws, {}, mutate=lambda root: (root / "topics/link.md").symlink_to(outside))
    assert "paths" in rules(errs)


def test_non_markdown_file_in_topics(ws):
    assert rules(run(ws, {"topics/notes.txt": "hi"})) == {"paths"}


# -- core -----------------------------------------------------------------------
def test_core_over_capacity(ws):
    ws.cfg.core.max_tokens = 20
    core = "# Core\n\n" + "Prefers jasmine tea and long, detailed answers.[^e1] ^aaaaaaaa\n\n[^e1]: Sources: D1:1\n"
    assert rules(run(ws, {"topics/core.md": core})) == {"core"}


def test_core_unresolved_reference(ws):
    core = "# Core\n\nSee [group](events.md#^ffffffff).[^e1] ^aaaaaaaa\n\n[^e1]: Sources: D1:1\n"
    assert rules(run(ws, {"topics/core.md": core})) == {"core", "links"}


def test_core_missing(ws):
    assert "core" in rules(run(ws, {}, mutate=lambda root: (root / "topics/core.md").unlink()))
