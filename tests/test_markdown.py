from opensomem.markdown import normalize, parse_evidence, parse_topic, statements, time_precision

from conftest import VALID_EVENTS


def test_roundtrip_is_stable():
    doc = parse_topic(VALID_EVENTS, "topics/events.md")
    assert [b.kind for b in doc.blocks] == ["heading", "heading", "para", "para"]
    assert doc.paragraphs()[0].pid == "4a8b10cd"
    assert parse_topic(doc.render(), "topics/events.md").render() == doc.render()
    assert doc.render() == VALID_EVENTS


def test_statements_split_at_markers():
    s = statements("Joined A in May.[^a] Left in [June](x.md#^12345678).[^b][^c]")
    assert s == [("a", "Joined A in May."), ("b", "Left in June."), ("c", "Left in June.")]


def test_normalize_renumbers_and_drops_orphans():
    doc = parse_topic("X.[^zz] ^aaaaaaaa\n\nY.[^q] ^bbbbbbbb\n\n[^q]: Sources: D1:1\n[^zz]: Sources: D1:1\n[^orphan]: Sources: D1:1\n")
    normalize(doc)
    assert doc.render() == "X.[^e1] ^aaaaaaaa\n\nY.[^e2] ^bbbbbbbb\n\n[^e1]: Sources: D1:1\n[^e2]: Sources: D1:1\n"


def test_time_precision():
    assert time_precision("2026") == "year"
    assert time_precision("2026-05") == "month"
    assert time_precision("2026-02-28") == "day"
    assert time_precision("2026-02-30") is None
    assert time_precision("2026-13") is None
    assert time_precision("May 2026") is None


def test_parse_evidence():
    ev = parse_evidence("Time: 2026-05; Sources: D1:1, D2:5")
    assert ev.time == "2026-05" and ev.sources == ["D1:1", "D2:5"] and not ev.errors
    assert parse_evidence("Time: 2026").errors  # no sources
    assert parse_evidence("Sources: D1:1; Mood: happy").errors  # unknown key


def test_fenced_code_kept_whole():
    doc = parse_topic("```\na\n\nb\n```\n[^e1] ^aaaaaaaa\n\n[^e1]: Sources: D1:1\n")
    assert len(doc.paragraphs()) == 1
