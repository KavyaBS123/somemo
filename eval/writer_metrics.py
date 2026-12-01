"""Writer-side metrics computed from a finished SoMem workspace.

Definitions (ours; the paper does not define these metrics):

* **Validator rejection rate** = rejected proposals / proposals, over Writer proposals for session writes,
  reorganizations and repairs (``.somem/logs/writer.jsonl``). Ingest commits (no LLM) are excluded.
  Rejections are also broken down by validator rule.
* **Wrong-citation rate** = cited statements the judge model says are *not* supported by the Source records
  their footnote cites / cited statements judged. One unit = one footnote marker in a Topic paragraph
  (the statement it ends, plus its Source IDs). Unparseable judge replies are excluded and counted.
* **Core duplicates**: a Core paragraph is a duplicate if its word set (stopwords and footnote markers
  removed) has Jaccard similarity >= ``threshold`` with another Core paragraph (*within Core*) or with any
  non-Core Topic paragraph (*Core↔Topic*).
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

from opensomem.markdown import FOOTNOTE_MARK_RE, plain_text
from opensomem.search import tokenize
from opensomem.source import SourceStore
from opensomem.workspace import load_topics

_RULE = re.compile(r"^\[(\w+)\]")


def writer_log_stats(root: Path) -> dict[str, Any]:
    path = Path(root) / ".somem/logs/writer.jsonl"
    proposals = rejects = accepts = give_ups = 0
    by_rule: Counter[str] = Counter()
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            ev, reason = rec.get("event"), rec.get("reason")
            if ev == "proposal":
                proposals += 1
            elif ev == "reject" and reason != "ingest":
                rejects += 1
                rules = {m.group(1) for e in rec.get("errors", []) if (m := _RULE.match(str(e)))}
                by_rule.update(rules or {"unknown"})
            elif ev == "accept" and reason != "ingest":
                accepts += 1
            elif ev == "give_up":
                give_ups += 1
    return {"proposals": proposals, "rejected": rejects, "accepted": accepts, "give_ups": give_ups,
            "rejection_rate": (rejects / proposals) if proposals else None,
            "rejections_by_rule": dict(sorted(by_rule.items()))}


def word_set(text: str) -> set[str]:
    return set(tokenize(plain_text(FOOTNOTE_MARK_RE.sub(" ", text))))


def jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if (a or b) else 0.0


def core_duplicates(root: Path, core_path: str, threshold: float) -> dict[str, Any]:
    docs = load_topics(Path(root))
    core = docs.get(core_path)
    core_paras = [(b.pid, word_set(b.text)) for b in core.paragraphs()] if core else []
    other = [(p, b.pid, word_set(b.text)) for p, d in docs.items() if p != core_path for b in d.paragraphs()]
    within, with_topic, pairs = set(), set(), []
    for i, (pid, w) in enumerate(core_paras):
        if not w:
            continue
        for j, (pid2, w2) in enumerate(core_paras):
            if j != i and w2 and jaccard(w, w2) >= threshold:
                within.add(pid)
                if j > i:
                    pairs.append({"core": pid, "other": f"{core_path}#^{pid2}", "jaccard": round(jaccard(w, w2), 3)})
        for path, pid2, w2 in other:
            if w2 and jaccard(w, w2) >= threshold:
                with_topic.add(pid)
                pairs.append({"core": pid, "other": f"{path}#^{pid2}", "jaccard": round(jaccard(w, w2), 3)})
    n = len(core_paras)
    dup = within | with_topic
    return {"core_paragraphs": n, "core_dup_within": len(within), "core_dup_topic": len(with_topic),
            "core_dup_any": len(dup), "core_dup_rate": (len(dup) / n) if n else None, "threshold": threshold,
            "pairs": pairs}


def citation_units(root: Path) -> list[dict[str, Any]]:
    """One unit per footnote marker: the statement it ends, its paragraph, and its Source IDs."""
    out = []
    for path, doc in sorted(load_topics(Path(root)).items()):
        for b in doc.paragraphs():
            for label, statement, ev in doc.evidence_for(b):
                sources = list(ev.sources) if ev else []
                uid = hashlib.sha256(json.dumps([path, b.pid, label, statement, sources]).encode()).hexdigest()[:16]
                out.append({"uid": uid, "path": path, "pid": b.pid, "label": label,
                            "statement": plain_text(FOOTNOTE_MARK_RE.sub("", statement)).strip(),
                            "paragraph": plain_text(FOOTNOTE_MARK_RE.sub("", b.text)).strip(),
                            "sources": sources})
    return out


def sample_units(units: list[dict[str, Any]], n: int, seed: int) -> list[dict[str, Any]]:
    if not n or n >= len(units):
        return units
    idx = sorted(random.Random(seed).sample(range(len(units)), n))
    return [units[i] for i in idx]


def citation_user_message(root: Path, unit: dict[str, Any]) -> str | None:
    """``None`` when the unit cites nothing resolvable (counted deterministically, not sent to the judge)."""
    store = SourceStore(Path(root))
    recs = [store.get(s) for s in unit["sources"]]
    recs = [r for r in recs if r is not None]
    if not recs:
        return None
    lines = "\n".join(f"[{r.id}] ({r.observed}) {r.speaker}: {r.text}" for r in recs)
    return (f"Paragraph (context):\n{unit['paragraph']}\n\nStatement to check:\n{unit['statement']}\n\n"
            f"Cited records:\n{lines}")
