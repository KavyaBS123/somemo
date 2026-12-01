"""Audit a SoMem workspace.

    python -m eval.audit_memory WORKSPACE --config eval/config.toml      # judge from [judge] (+ [endpoint])
    python -m eval.audit_memory WORKSPACE --judge-model MODEL             # NVIDIA endpoint defaults
    python -m eval.audit_memory WORKSPACE --no-judge                      # deterministic checks only, no calls
    python eval/audit_memory.py WORKSPACE ...                             # same, as a script

Reports:

1. **Writer log** (``.somem/logs/writer.jsonl``): accepted/rejected proposals, rejection reasons (by validator
   rule and by normalized message), and attempts per Writer run (session write, reorganization, repair).
2. **Citations**: one judge call per Topic paragraph (fixed model, temperature from config) checks every
   citation marker in it. Is the claim supported by the cited Source records, and is the footnote Time the
   event date? Wrong-citation rate = unsupported / citations judged. Citations whose Source IDs do not resolve
   count as unsupported without a call. Wrong-time rate = Time judged not the event date / Times judged.
3. **Duplicates**: paragraph pairs in different files (``--include-same-file`` for all pairs) whose word sets
   (stopwords and footnote markers removed) are identical (*duplicate*) or have Jaccard >= ``--dup-threshold``
   (*near-duplicate*).
4. **Core event details**: the same judge call classifies each Core paragraph as durable fact vs event detail.
   A deterministic signal is also reported: a day-precision footnote Time, or a date or relative-time
   expression in the text.

Judge replies are cached persistently (default ``eval/cache/llm``, outside the workspace), so a rerun or a run
resumed after a quota stop makes no repeat calls. A daily-quota 429 stops immediately (exit 75). The
workspace is only read.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

if __package__ in (None, ""):  # run as a script: make the repo root importable
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from opensomem.agent import extract_json  # noqa: E402
from opensomem.config import LLMConfig  # noqa: E402
from opensomem.markdown import FOOTNOTE_MARK_RE, plain_text, time_precision  # noqa: E402
from opensomem.source import SourceStore  # noqa: E402
from opensomem.workspace import load_topics  # noqa: E402

from eval.config import PROMPTS_DIR, EndpointCfg, load_eval_config  # noqa: E402
from eval.judge import strip_think  # noqa: E402
from eval.llmcache import EvalLLMClient  # noqa: E402
from eval.transport import HTTPTransport, QuotaExhausted  # noqa: E402
from eval.writer_metrics import jaccard, word_set  # noqa: E402

AUDIT_SYSTEM = (PROMPTS_DIR / "audit_paragraph_v1.md").read_text(encoding="utf-8").strip() + "\n"
EXIT_QUOTA = 75


# =========================================================================== 1. Writer log

_RULE = re.compile(r"^\[(\w+)\]\s*")


def normalize_reason(err: str) -> str:
    """Collapse IDs, paths and numbers so identical failure modes group together."""
    s = _RULE.sub("", str(err))
    s = re.sub(r"\^[0-9a-f]{8}\b", "^<id>", s)
    s = re.sub(r"\bD\d+:\d+\b", "D<s>:<m>", s)
    s = re.sub(r"\btopics/[\w./-]+\.md(:\d+)?", "<file>", s)
    s = re.sub(r"\[\^[^\]]+\]", "[^<fn>]", s)
    s = re.sub(r"\d+", "N", s)
    return s.strip()


def writer_runs(log_path: Path) -> list[dict[str, Any]]:
    """Group writer.jsonl into Writer runs: each run is one agent loop (one session write, reorg or repair)."""
    runs: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None

    def new(rec):
        return {"reason": rec.get("reason"), "session": rec.get("session"), "attempts": 0, "rejected": 0,
                "accepted": False, "gave_up": False, "errors": [], "outcome": None}

    if not log_path.exists():
        return runs
    for line in log_path.read_text(encoding="utf-8").splitlines():
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        ev, reason = rec.get("event"), rec.get("reason")
        if reason == "ingest":
            continue  # code-only Source commits, not Writer proposals
        if ev == "proposal":
            if cur is None or rec.get("attempt") == 1:
                if cur is not None:      # previous run never logged its end
                    cur["outcome"] = "incomplete"
                    runs.append(cur)
                cur = new(rec)
            cur["attempts"] = max(cur["attempts"], int(rec.get("attempt") or 0))
        elif ev == "reject" and cur is not None:
            cur["rejected"] += 1
            cur["errors"].append([str(e) for e in rec.get("errors", [])])
        elif ev == "accept" and cur is not None:
            cur["accepted"] = True
        elif ev == "give_up" and cur is not None:
            cur["gave_up"] = True
        elif ev == "trajectory":
            run = cur or new(rec)
            if run["accepted"]:
                run["outcome"] = "accepted"
            elif run["gave_up"]:
                run["outcome"] = "gave_up"          # validator rejected every allowed attempt
            elif run["attempts"] == 0:
                run["outcome"] = f"no_proposal ({rec.get('stopped')})"
            else:
                run["outcome"] = f"not_accepted ({rec.get('stopped')})"
            runs.append(run)
            cur = None
    if cur is not None:
        cur["outcome"] = "incomplete"
        runs.append(cur)
    return runs


def writer_log_report(root: Path) -> dict[str, Any]:
    runs = writer_runs(root / ".somem/logs/writer.jsonl")
    proposals = sum(r["attempts"] for r in runs)
    rejected = sum(r["rejected"] for r in runs)
    by_rule: Counter[str] = Counter()
    by_reason: Counter[str] = Counter()
    for r in runs:
        for errs in r["errors"]:
            for e in errs:
                m = _RULE.match(e)
                by_rule[m.group(1) if m else "unknown"] += 1
                by_reason[f"[{m.group(1) if m else 'unknown'}] {normalize_reason(e)}"] += 1
    writes = [r for r in runs if r["reason"] == "write"]
    return {
        "proposals": proposals, "accepted": sum(1 for r in runs if r["accepted"]), "rejected": rejected,
        "rejection_rate": rejected / proposals if proposals else None,
        "errors_by_rule": dict(by_rule.most_common()), "top_reasons": by_reason.most_common(),
        "runs": [{k: v for k, v in r.items() if k not in ("errors", "gave_up")} for r in runs],
        "sessions": len(writes),
        "sessions_first_try": sum(1 for r in writes if r["accepted"] and r["attempts"] == 1),
        "sessions_after_retry": sum(1 for r in writes if r["accepted"] and r["attempts"] > 1),
        "sessions_not_accepted": sum(1 for r in writes if not r["accepted"]),
        "mean_attempts_per_session": (sum(r["attempts"] for r in writes) / len(writes)) if writes else None,
    }


# =========================================================================== shared: paragraphs

@dataclass
class Citation:
    cid: str                 # c1, c2, ... within the paragraph (one per footnote marker)
    label: str
    statement: str
    time: str | None
    sources: list[str]
    resolved: list[str]      # Source IDs that exist
    verdict: dict[str, Any] = field(default_factory=dict)


@dataclass
class Paragraph:
    path: str
    pid: str
    text: str
    is_core: bool
    citations: list[Citation]
    core_kind: str | None = None
    judge_status: str = "not_judged"     # not_judged | judged | partial | unparsed | no_citations


def load_paragraphs(root: Path, core_path: str) -> list[Paragraph]:
    store = SourceStore(root)
    known = set(store.records())
    out = []
    for path, doc in sorted(load_topics(root).items()):
        for b in doc.paragraphs():
            cits = []
            for i, (label, statement, ev) in enumerate(doc.evidence_for(b), start=1):
                srcs = list(ev.sources) if ev else []
                cits.append(Citation(f"c{i}", label, plain_text(statement).strip(), ev.time if ev else None, srcs,
                                     [s for s in srcs if s in known]))
            out.append(Paragraph(path, b.pid or "", b.text, path == core_path, cits))
    return out


# =========================================================================== 2 + 4. judge

def judge_message(root: Path, p: Paragraph) -> str:
    store = SourceStore(root)
    lines = [f"Paragraph ({p.path} ^{p.pid}){' — CORE PARAGRAPH' if p.is_core else ''}:", p.text, ""]
    if p.citations:
        lines.append("Citations:")
        for c in p.citations:
            lines.append(f"- {c.cid} (marker [^{c.label}]): Time: {c.time or '(none)'}; "
                         f"Sources: {', '.join(c.sources) or '(none)'}")
            lines.append(f"  claim: {c.statement}")
        ids = sorted({s for c in p.citations for s in c.resolved},
                     key=lambda s: tuple(int(x) for x in s.lstrip("D").split(":")))
        lines += ["", "Cited records:"]
        for sid in ids:
            r = store.get(sid)
            lines.append(f"[{r.id}] (date {r.observed}) {r.speaker}: {r.text}")
        missing = sorted({s for c in p.citations for s in c.sources} - set(ids))
        if missing:
            lines.append(f"(not found in Source: {', '.join(missing)})")
    else:
        lines.append("Citations: (none)")
    return "\n".join(lines)


def _tri(v: Any) -> bool | None:
    if isinstance(v, bool):
        return v
    if isinstance(v, str) and v.strip().lower() in ("true", "false"):
        return v.strip().lower() == "true"
    return None


def apply_verdict(p: Paragraph, reply: str) -> None:
    obj = extract_json(strip_think(reply))
    if obj is None:
        p.judge_status = "unparsed"
        return
    got = {str(c.get("id")): c for c in obj.get("citations") or [] if isinstance(c, dict)}
    n_ok = 0
    for c in p.citations:
        v = got.get(c.cid)
        if v is None or _tri(v.get("supported")) is None:
            continue
        c.verdict = {"supported": _tri(v.get("supported")), "time_is_event_date": _tri(v.get("time_is_event_date")),
                     "reason": str(v.get("reason", ""))[:300]}
        n_ok += 1
    if p.is_core:
        kind = str(obj.get("core_kind") or "").strip().lower()
        p.core_kind = kind if kind in ("durable", "event") else None
    complete = n_ok == len(p.citations) and (not p.is_core or p.core_kind is not None)
    p.judge_status = "judged" if complete else ("partial" if n_ok or p.core_kind else "unparsed")


def judge_paragraphs(root: Path, paras: list[Paragraph], client: EvalLLMClient,
                     progress=lambda i, n: None) -> None:
    for i, p in enumerate(paras, 1):
        # Unresolvable Source IDs are wrong citations by construction; no model needed for those.
        for c in p.citations:
            if not c.resolved:
                c.verdict = {"supported": False, "time_is_event_date": None, "reason": "no cited Source record exists"}
        needs_call = any(c.resolved for c in p.citations) or p.is_core
        if not needs_call:
            p.judge_status = "no_citations" if not p.citations else "judged"
            continue
        reply = client.complete(AUDIT_SYSTEM, [{"role": "user", "content": judge_message(root, p)}])
        apply_verdict(p, reply)
        for c in p.citations:  # keep the deterministic verdict for unresolvable ones
            if not c.resolved:
                c.verdict = {"supported": False, "time_is_event_date": None, "reason": "no cited Source record exists"}
        progress(i, len(paras))


def citation_report(paras: list[Paragraph]) -> dict[str, Any]:
    cits = [c for p in paras for c in p.citations]
    sup = [c for c in cits if c.verdict.get("supported") is not None]
    unsupported = [c for c in sup if c.verdict["supported"] is False]
    timed = [c for c in cits if c.verdict.get("time_is_event_date") is not None]
    wrong_time = [c for c in timed if c.verdict["time_is_event_date"] is False]
    where = {id(c): p for p in paras for c in p.citations}
    item = lambda c: {"path": where[id(c)].path, "pid": where[id(c)].pid, "marker": c.label, "time": c.time,
                      "sources": c.sources, "claim": c.statement, "reason": c.verdict.get("reason")}
    return {"paragraphs": len(paras), "paragraphs_without_citations": sum(1 for p in paras if not p.citations),
            "citations": len(cits), "citations_judged": len(sup), "unsupported": len(unsupported),
            "unresolvable_sources": sum(1 for c in cits if not c.resolved),
            "wrong_citation_rate": len(unsupported) / len(sup) if sup else None,
            "times_judged": len(timed), "time_not_event_date": len(wrong_time),
            "wrong_time_rate": len(wrong_time) / len(timed) if timed else None,
            "unjudged_paragraphs": sum(1 for p in paras if p.judge_status in ("unparsed", "partial")),
            "unsupported_items": [item(c) for c in unsupported], "wrong_time_items": [item(c) for c in wrong_time]}


# =========================================================================== 3. duplicates

def duplicate_pairs(paras: list[Paragraph], threshold: float, include_same_file: bool) -> list[dict[str, Any]]:
    words = [word_set(p.text) for p in paras]
    out = []
    for i in range(len(paras)):
        for j in range(i + 1, len(paras)):
            a, b = paras[i], paras[j]
            if (a.path == b.path and not include_same_file) or not words[i] or not words[j]:
                continue
            sim = jaccard(words[i], words[j])
            if sim >= threshold:
                out.append({"kind": "duplicate" if words[i] == words[j] else "near-duplicate",
                            "jaccard": round(sim, 3), "a": f"{a.path}#^{a.pid}", "b": f"{b.path}#^{b.pid}",
                            "a_text": _short(a.text), "b_text": _short(b.text)})
    return sorted(out, key=lambda d: -d["jaccard"])


# =========================================================================== 4. Core heuristic

_MONTHS = r"(jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*"
_DATEISH = re.compile(
    rf"\b\d{{4}}-\d{{2}}-\d{{2}}\b|\b{_MONTHS}\.?\s+\d{{1,2}}(st|nd|rd|th)?\b|\b\d{{1,2}}(st|nd|rd|th)?\s+(of\s+)?{_MONTHS}\b"
    r"|\b(yesterday|today|tomorrow|tonight|last|next|this)\s+(week|weekend|month|year|night|monday|tuesday|"
    r"wednesday|thursday|friday|saturday|sunday)\b|\b(yesterday|tomorrow|tonight)\b", re.I)


def core_event_signals(p: Paragraph) -> list[str]:
    sig = []
    if any(c.time and time_precision(c.time) == "day" for c in p.citations):
        sig.append("day-precision Time")
    m = _DATEISH.search(plain_text(FOOTNOTE_MARK_RE.sub(" ", p.text)))
    if m:
        sig.append(f"date in text ({m.group(0)!r})")
    return sig


def core_report(paras: list[Paragraph]) -> dict[str, Any]:
    core = [p for p in paras if p.is_core]
    items = []
    for p in core:
        sig = core_event_signals(p)
        if p.core_kind == "event" or sig:
            items.append({"pid": p.pid, "judge": p.core_kind, "signals": sig, "text": _short(p.text)})
    judged = [p for p in core if p.core_kind]
    return {"core_paragraphs": len(core), "core_judged": len(judged),
            "core_event_judge": sum(1 for p in core if p.core_kind == "event"),
            "core_event_heuristic": sum(1 for p in core if core_event_signals(p)), "items": items}


# =========================================================================== driver

def _short(text: str, n: int = 140) -> str:
    t = " ".join(plain_text(FOOTNOTE_MARK_RE.sub("", text)).split())
    return t if len(t) <= n else t[: n - 1] + "…"


def audit(root: Path, *, client: EvalLLMClient | None, core_path: str = "topics/core.md",
          dup_threshold: float = 0.8, include_same_file: bool = False, max_paragraphs: int = 0,
          progress=lambda i, n: None) -> dict[str, Any]:
    root = Path(root)
    if not (root / ".somem/state.json").exists():
        raise FileNotFoundError(f"{root} is not a SoMem workspace (no .somem/state.json)")
    paras = load_paragraphs(root, core_path)
    judged = paras[:max_paragraphs] if max_paragraphs else paras
    result: dict[str, Any] = {"workspace": str(root), "judge": client.name if client else None,
                              "writer": writer_log_report(root)}
    if client is not None:
        judge_paragraphs(root, judged, client, progress)
        result["judge_calls"] = client.since(0).as_dict()
    result["citations"] = citation_report(judged) if client else None
    result["paragraphs_judged_scope"] = len(judged)
    result["duplicates"] = duplicate_pairs(paras, dup_threshold, include_same_file)
    result["dup_threshold"] = dup_threshold
    result["core"] = core_report(paras)
    return result


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{100 * x:.1f}%"


def format_summary(r: dict[str, Any], show: int = 10) -> str:
    w, c, d, k = r["writer"], r["citations"], r["duplicates"], r["core"]
    rows = [
        ("Writer proposals (accepted / rejected)", f"{w['proposals']} ({w['accepted']} / {w['rejected']})"),
        ("Validator rejection rate", f"{_pct(w['rejection_rate'])}"),
        ("Sessions: 1st try / after retry / not accepted",
         f"{w['sessions_first_try']} / {w['sessions_after_retry']} / {w['sessions_not_accepted']} (of {w['sessions']})"),
        ("Mean attempts per session",
         "n/a" if w["mean_attempts_per_session"] is None else f"{w['mean_attempts_per_session']:.2f}"),
    ]
    if c is None:
        rows.append(("Wrong-citation rate", "not judged (--no-judge)"))
    else:
        rows += [("Wrong-citation rate", f"{_pct(c['wrong_citation_rate'])} ({c['unsupported']}/{c['citations_judged']})"),
                 ("Footnote Time ≠ event date", f"{_pct(c['wrong_time_rate'])} ({c['time_not_event_date']}/{c['times_judged']})")]
        if c["unjudged_paragraphs"]:
            rows.append(("Paragraphs with unparsed judge replies", str(c["unjudged_paragraphs"])))
    n_dup = sum(1 for x in d if x["kind"] == "duplicate")
    rows += [(f"Duplicate / near-duplicate pairs (Jaccard ≥ {r['dup_threshold']})", f"{n_dup} / {len(d) - n_dup}"),
             ("Core paragraphs with event details: judge / heuristic",
              f"{k['core_event_judge'] if r['citations'] is not None else 'n/a'} / {k['core_event_heuristic']}"
              f" (of {k['core_paragraphs']})")]
    width = max(len(a) for a, _ in rows)
    out = [f"Audit of {r['workspace']}" + (f" — judge {r['judge']}" if r["judge"] else ""), ""]
    out += [f"  {a.ljust(width)}  {b}" for a, b in rows]
    if r.get("judge_calls"):
        jc = r["judge_calls"]
        out.append(f"\n  judge calls: {jc['requests']} ({jc['cache_hits']} cached), "
                   f"{jc['input_tokens']:,} input / {jc['output_tokens']:,} output tokens")

    def section(title, items, fmt):
        if items:
            out.append(f"\n{title} (top {min(show, len(items))} of {len(items)}):")
            out.extend(f"  - {fmt(x)}" for x in items[:show])

    section("Rejection reasons", w["top_reasons"], lambda x: f"{x[1]}× {x[0]}")
    section("Writer runs not accepted", [x for x in w["runs"] if x["outcome"] != "accepted"],
            lambda x: f"{x['reason']} session={x['session']}: {x['outcome']} after {x['attempts']} attempt(s)")
    if c:
        section("Unsupported citations", c["unsupported_items"],
                lambda x: f"{x['path']}#^{x['pid']} [^{x['marker']}] {x['sources']}: {_short(x['claim'], 90)} — {x['reason']}")
        section("Time is not the event date", c["wrong_time_items"],
                lambda x: f"{x['path']}#^{x['pid']} [^{x['marker']}] Time {x['time']}: {x['reason']}")
    section("Duplicates", d, lambda x: f"{x['kind']} {x['jaccard']}: {x['a']} ~ {x['b']}: {x['a_text'][:80]}")
    section("Core paragraphs with event details", k["items"],
            lambda x: f"^{x['pid']} judge={x['judge'] or 'n/a'} {'; '.join(x['signals'])}: {x['text'][:90]}")
    return "\n".join(out)


def make_judge_client(args) -> EvalLLMClient:
    if args.config:
        cfg = load_eval_config(args.config)
        llm = cfg.llm("judge")
        cache_dir = args.cache_dir or str(Path(cfg.run.cache_dir) / "llm")
        quota = cfg.quota
        transport = HTTPTransport(fatal_patterns=quota.fatal_patterns, max_retry_after_s=quota.max_retry_after_s,
                                  daily_patterns=quota.daily_patterns, transient_patterns=quota.transient_patterns)
    else:
        ep = EndpointCfg()
        llm = LLMConfig(provider=ep.provider, model="", base_url=ep.base_url, api_key_env=ep.api_key_env,
                        temperature=0.0, max_tokens=4096, cache=False)
        cache_dir = args.cache_dir or "eval/cache/llm"
        transport = HTTPTransport()
    for attr, val in (("model", args.judge_model), ("provider", args.provider), ("base_url", args.base_url),
                      ("api_key_env", args.api_key_env), ("max_tokens", args.max_tokens)):
        if val:
            setattr(llm, attr, val)
    if not llm.model or llm.model == "REPLACE_ME":
        raise SystemExit("error: no judge model: pass --judge-model or --config with [judge] model set "
                         "(or --no-judge for the deterministic checks only)")
    return EvalLLMClient(llm, cache_dir=Path(cache_dir), role="audit_judge", transport=transport)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m eval.audit_memory", description=__doc__.split("\n\n")[0])
    ap.add_argument("workspace")
    ap.add_argument("--config", help="eval TOML: uses [judge], [endpoint], [quota] and run.cache_dir")
    ap.add_argument("--judge-model")
    ap.add_argument("--provider")
    ap.add_argument("--base-url")
    ap.add_argument("--api-key-env")
    ap.add_argument("--max-tokens", type=int)
    ap.add_argument("--cache-dir", help="persistent judge cache (default eval/cache/llm)")
    ap.add_argument("--no-judge", action="store_true", help="skip the LLM checks (no network)")
    ap.add_argument("--core-path", default="topics/core.md")
    ap.add_argument("--dup-threshold", type=float, default=0.8)
    ap.add_argument("--include-same-file", action="store_true", help="also report duplicates within one file")
    ap.add_argument("--max-paragraphs", type=int, default=0, help="judge only the first N paragraphs (file order)")
    ap.add_argument("--show", type=int, default=10, help="items listed per section")
    ap.add_argument("--json", help="write the full audit (every item) to this file")
    args = ap.parse_args(argv)

    client = None if args.no_judge else make_judge_client(args)
    progress = lambda i, n: print(f"\r  judging paragraphs {i}/{n}", end="", file=sys.stderr, flush=True)
    try:
        result = audit(Path(args.workspace), client=client, core_path=args.core_path,
                       dup_threshold=args.dup_threshold, include_same_file=args.include_same_file,
                       max_paragraphs=args.max_paragraphs, progress=progress)
    except QuotaExhausted as exc:
        print(f"\nQuota exhausted, stopping: {exc}\nJudged paragraphs are cached; rerun to continue.", file=sys.stderr)
        return EXIT_QUOTA
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if client:
        print(file=sys.stderr)
    print(format_summary(result, args.show))
    if args.json:
        Path(args.json).write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"\nfull audit: {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
