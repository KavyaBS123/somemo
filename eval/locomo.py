"""LoCoMo loader (snap-research/locomo ``data/locomo10.json``).

Each sample has ``conversation`` (``speaker_a``, ``speaker_b``, ``session_<n>`` turn lists and
``session_<n>_date_time`` strings like ``"1:56 pm on 8 May, 2023"``) and ``qa`` (question, answer,
evidence, category). Category 5 (adversarial) has no ``answer`` and is excluded by default.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

# Conventional names for LoCoMo's numeric categories (as used by Mem0/LightMem-style evaluations).
# Sanity-checked against the data: category 2 questions ask "When did ...", category 4 is the largest set.
CATEGORY_NAMES = {1: "multi-hop", 2: "temporal", 3: "open-domain", 4: "single-hop", 5: "adversarial"}

MONTHS = {m: i for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
     "november", "december"], start=1)}
_DT_RE = re.compile(r"^\s*(\d{1,2}):(\d{2})\s*(am|pm)\s+on\s+(\d{1,2})\s+([A-Za-z]+),?\s+(\d{4})\s*$", re.I)


def parse_locomo_datetime(value: str) -> str:
    """``"1:56 pm on 8 May, 2023"`` → ``"2023-05-08T13:56"``."""
    m = _DT_RE.match(value)
    if not m:
        raise ValueError(f"unrecognized LoCoMo date_time {value!r}")
    hh, mm, ampm, day, month, year = m.groups()
    h = int(hh) % 12 + (12 if ampm.lower() == "pm" else 0)
    mon = MONTHS.get(month.lower())
    if mon is None:
        raise ValueError(f"unrecognized month in {value!r}")
    return f"{int(year):04d}-{mon:02d}-{int(day):02d}T{h:02d}:{mm}"


@dataclass
class Turn:
    dia_id: str
    speaker: str
    text: str            # turn text, with the image caption appended when the turn shares an image


@dataclass
class Session:
    index: int
    date_time: str       # raw LoCoMo string
    observed: str        # YYYY-MM-DDTHH:MM

    turns: list[Turn] = field(default_factory=list)

    @property
    def date(self) -> str:
        return self.observed[:10]


@dataclass
class Question:
    qid: str             # "<sample_id>#q<index in the original qa list>"
    conversation: str
    index: int
    question: str
    answer: str
    category: int
    evidence: list[str] = field(default_factory=list)


@dataclass
class Conversation:
    sample_id: str
    speaker_a: str
    speaker_b: str
    sessions: list[Session]
    questions: list[Question]

    def turn(self, dia_id: str) -> tuple[Session, Turn] | None:
        s, _, i = dia_id.lstrip("D").partition(":")
        try:
            sess = self.sessions[int(s) - 1]
            return sess, sess.turns[int(i) - 1]
        except (ValueError, IndexError):
            return None


def turn_text(raw: dict) -> str:
    text = str(raw.get("text", ""))
    cap = raw.get("blip_caption")
    if cap:
        text = f"{text} [shares an image: {cap}]".strip()
    return text


def parse_conversation(sample: dict, categories: list[int]) -> Conversation:
    conv = sample["conversation"]
    sid = sample["sample_id"]
    sessions: list[Session] = []
    n = 1
    while f"session_{n}" in conv:
        raw_dt = conv[f"session_{n}_date_time"]
        sess = Session(n, raw_dt, parse_locomo_datetime(raw_dt))
        for i, t in enumerate(conv[f"session_{n}"], start=1):
            # SoMem assigns Source IDs D<session>:<message> in ingestion order; they must equal LoCoMo's.
            if t["dia_id"] != f"D{n}:{i}":
                raise ValueError(f"{sid}: turn {t['dia_id']} is at position D{n}:{i}; IDs would not line up")
            sess.turns.append(Turn(t["dia_id"], str(t["speaker"]), turn_text(t)))
        sessions.append(sess)
        n += 1
    leftover = [k for k in conv if re.fullmatch(r"session_\d+", k) and int(k.split("_")[1]) >= n]
    if leftover:
        raise ValueError(f"{sid}: non-contiguous sessions {leftover}")
    questions = []
    for idx, q in enumerate(sample["qa"]):
        cat = int(q["category"])
        if cat not in categories:
            continue
        if "answer" not in q:
            raise ValueError(f"{sid} qa[{idx}] (category {cat}) has no answer")
        questions.append(Question(f"{sid}#q{idx}", sid, idx, str(q["question"]), str(q["answer"]), cat,
                                  [str(e) for e in q.get("evidence", [])]))
    return Conversation(sid, conv["speaker_a"], conv["speaker_b"], sessions, questions)


def load_locomo(path: Path | str, sample_ids: list[str], categories: list[int]) -> list[Conversation]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    by_id = {s["sample_id"]: s for s in data}
    missing = [s for s in sample_ids if s not in by_id]
    if missing:
        raise ValueError(f"unknown LoCoMo sample_id(s) {missing}; available: {sorted(by_id)}")
    return [parse_conversation(by_id[s], categories) for s in sample_ids]


def select_questions(conv: Conversation, limit_per_category: int = 0) -> list[Question]:
    """All questions, or the first ``limit_per_category`` of each category in file order (deterministic)."""
    if not limit_per_category:
        return list(conv.questions)
    seen: dict[int, int] = {}
    out = []
    for q in conv.questions:
        if seen.get(q.category, 0) < limit_per_category:
            out.append(q)
            seen[q.category] = seen.get(q.category, 0) + 1
    return out


def session_messages(sess: Session) -> list[dict]:
    """Messages in the format ``SoMem.ingest`` expects."""
    return [{"speaker": t.speaker, "text": t.text, "time": sess.observed} for t in sess.turns]


def render_record(sess: Session, turn: Turn) -> str:
    return f"[{turn.dia_id}] ({sess.date_time}) {turn.speaker}: {turn.text}"


def render_transcript(conv: Conversation) -> str:
    parts = []
    for s in conv.sessions:
        parts.append(f"## Session {s.index} ({s.date_time})")
        parts += [f"[{t.dia_id}] {t.speaker}: {t.text}" for t in s.turns]
        parts.append("")
    return "\n".join(parts).rstrip() + "\n"


def render_records(conv: Conversation, dia_ids: list[str]) -> str:
    """Selected records in chronological order (ties impossible: IDs are unique)."""
    def order(d: str) -> tuple[int, int]:
        s, _, i = d.lstrip("D").partition(":")
        return int(s), int(i)
    lines = []
    for d in sorted(set(dia_ids), key=order):
        hit = conv.turn(d)
        if hit:
            lines.append(render_record(*hit))
    return "\n".join(lines) + ("\n" if lines else "")
