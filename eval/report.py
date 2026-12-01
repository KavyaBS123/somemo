"""CSV outputs and the Markdown report, computed only from what the run recorded.

Nothing here invents a value: a cell with no underlying data is written as empty (CSV) or ``n/a`` (report),
and every count of missing / errored / unparsed items is reported next to the accuracies.
"""
from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import SYSTEMS, EvalConfig
from .harness import BUILD_STATE, JsonlStore, qkey
from .locomo import CATEGORY_NAMES, Conversation, select_questions
from .stats import bootstrap_mean, paired_bootstrap_diff
from .writer_metrics import citation_units, core_duplicates, sample_units, writer_log_stats

RESULT_COLUMNS = ["conversation", "qid", "category", "category_name", "system", "status", "label", "correct",
                  "question", "gold", "answer", "error", "requests", "cache_hits", "input_tokens", "output_tokens",
                  "latency_s", "embed_requests", "reader_turns", "reader_stopped", "retrieved",
                  "judge_requests", "judge_input_tokens", "judge_output_tokens", "judge_latency_s"]


def _write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in columns})


# --------------------------------------------------------------------------- rows

def result_rows(run_dir: Path, cfg: EvalConfig, convs: list[Conversation]) -> list[dict[str, Any]]:
    answers = JsonlStore(run_dir / "answers.jsonl").records
    judgments = JsonlStore(run_dir / "judgments.jsonl").records
    systems = [s for s in SYSTEMS if s in cfg.run.systems]
    rows = []
    for conv in convs:
        for q in select_questions(conv, cfg.run.limit_per_category):
            for system in systems:
                key = qkey(conv.sample_id, system, q.qid)
                a, j = answers.get(key), judgments.get(key)
                row: dict[str, Any] = {"conversation": conv.sample_id, "qid": q.qid, "category": q.category,
                                       "category_name": CATEGORY_NAMES.get(q.category, ""), "system": system,
                                       "question": q.question, "gold": q.answer}
                if a is None:
                    row["status"] = "missing"
                elif a.get("status") != "ok":
                    row.update(status="answer_error", error=a.get("error"))
                else:
                    row.update({k: a.get(k) for k in ("answer", "requests", "cache_hits", "input_tokens",
                                                      "output_tokens", "latency_s", "embed_requests",
                                                      "reader_turns", "reader_stopped")})
                    if a.get("retrieved") is not None:
                        row["retrieved"] = " ".join(a["retrieved"])
                    if j is None:
                        row["status"] = "not_judged"
                    elif j.get("status") != "ok":
                        row.update(status="judge_error", error=j.get("error"))
                    else:
                        row.update({k: j.get(k) for k in ("judge_requests", "judge_input_tokens",
                                                          "judge_output_tokens", "judge_latency_s")})
                        row["label"] = j["label"]
                        if j["label"] in ("CORRECT", "WRONG"):
                            row.update(status="ok", correct=int(j["label"] == "CORRECT"))
                        else:
                            row["status"] = "unparsed_judgment"
                rows.append(row)
    return rows


def summary_rows(rows: list[dict[str, Any]], cfg: EvalConfig) -> list[dict[str, Any]]:
    rc = cfg.report
    systems = [s for s in SYSTEMS if s in cfg.run.systems]
    cats = sorted({r["category"] for r in rows})
    out = []
    for system in systems:
        mine = [r for r in rows if r["system"] == system]
        for cat in [*cats, "all"]:
            sel = [r for r in mine if cat == "all" or r["category"] == cat]
            vals = [float(r["correct"]) for r in sel if r.get("status") == "ok"]
            bs = bootstrap_mean(vals, samples=rc.bootstrap_samples, seed=rc.bootstrap_seed, ci=rc.ci)
            count = lambda st: sum(1 for r in sel if r.get("status") == st)
            out.append({"system": system, "category": cat,
                        "category_name": CATEGORY_NAMES.get(cat, "overall") if cat != "all" else "overall",
                        "n_questions": len(sel), "n_judged": len(vals), "n_correct": int(sum(vals)),
                        "accuracy": bs[0] if bs else None, "ci_low": bs[1] if bs else None,
                        "ci_high": bs[2] if bs else None, "n_missing": count("missing") + count("not_judged"),
                        "n_errors": count("answer_error") + count("judge_error"),
                        "n_unparsed": count("unparsed_judgment")})
    return out


def paired_rows(rows: list[dict[str, Any]], cfg: EvalConfig) -> list[dict[str, Any]]:
    """Comparator vs reference on questions both have a CORRECT/WRONG label for (difference = comp - ref)."""
    rc = cfg.report
    ref = rc.reference_system
    systems = [s for s in SYSTEMS if s in cfg.run.systems and s != ref]
    if ref not in cfg.run.systems:
        return []
    by = {(r["system"], r["conversation"], r["qid"]): r for r in rows if r.get("status") == "ok"}
    out = []
    for comp in systems:
        pairs = [(by[(comp, c, q)]["correct"], by[(ref, c, q)]["correct"])
                 for (s, c, q) in by if s == comp and (ref, c, q) in by]
        a = [float(x) for x, _ in pairs]
        b = [float(y) for _, y in pairs]
        bs = paired_bootstrap_diff(a, b, samples=rc.bootstrap_samples, seed=rc.bootstrap_seed, ci=rc.ci) if pairs else None
        out.append({"comparator": comp, "reference": ref, "n_paired": len(pairs),
                    "both_correct": sum(1 for x, y in pairs if x and y),
                    "only_comparator": sum(1 for x, y in pairs if x and not y),
                    "only_reference": sum(1 for x, y in pairs if y and not x),
                    "both_wrong": sum(1 for x, y in pairs if not x and not y),
                    "diff": bs[0] if bs else None, "ci_low": bs[1] if bs else None,
                    "ci_high": bs[2] if bs else None})
    return out


def cost_rows(rows: list[dict[str, Any]], cfg: EvalConfig) -> list[dict[str, Any]]:
    out = []
    for system in [s for s in SYSTEMS if s in cfg.run.systems]:
        ans = [r for r in rows if r["system"] == system and r.get("requests") not in (None, "")]
        jud = [r for r in rows if r["system"] == system and r.get("judge_requests") not in (None, "")]
        n = len(ans)
        tot = lambda key, rs=ans: sum(float(r.get(key) or 0) for r in rs)
        out.append({"system": system, "n_answered": n,
                    "mean_requests": tot("requests") / n if n else None,
                    "mean_input_tokens": tot("input_tokens") / n if n else None,
                    "mean_output_tokens": tot("output_tokens") / n if n else None,
                    "mean_latency_s": tot("latency_s") / n if n else None,
                    "total_requests": int(tot("requests")) if n else None,
                    "total_input_tokens": int(tot("input_tokens")) if n else None,
                    "total_output_tokens": int(tot("output_tokens")) if n else None,
                    "cache_hits": int(tot("cache_hits")) if n else None,
                    "embed_requests": int(tot("embed_requests")) if n else None,
                    "judge_input_tokens": int(tot("judge_input_tokens", jud)) if jud else None,
                    "judge_output_tokens": int(tot("judge_output_tokens", jud)) if jud else None})
    return out


def writer_metric_rows(run_dir: Path, cfg: EvalConfig, convs: list[Conversation]) -> list[dict[str, Any]]:
    if "somem" not in cfg.run.systems:
        return []
    cites = JsonlStore(run_dir / "citations.jsonl").records
    out = []
    for conv in convs:
        mem = run_dir / "workspaces" / conv.sample_id / "somem" / "mem"
        row: dict[str, Any] = {"conversation": conv.sample_id, "sessions_total": len(conv.sessions)}
        sp = mem / BUILD_STATE
        if not sp.exists():
            row["build_status"] = "not_started"
            out.append(row)
            continue
        state = json.loads(sp.read_text(encoding="utf-8"))
        sess = state.get("sessions", [])
        row["build_status"] = "complete" if state.get("complete") else "partial"
        row["sessions_written"] = len(sess)
        row["sessions_accepted"] = sum(1 for s in sess if s.get("accepted"))
        steps = sess + ([state["final_reorg"]] if isinstance(state.get("final_reorg"), dict) else [])
        for k in ("requests", "cache_hits", "input_tokens", "output_tokens", "latency_s"):
            row[f"writer_{k}"] = round(sum(float(s.get(k) or 0) for s in steps), 3)
        log = writer_log_stats(mem)
        row.update(proposals=log["proposals"], rejected=log["rejected"], rejection_rate=log["rejection_rate"],
                   give_ups=log["give_ups"], rejections_by_rule=json.dumps(log["rejections_by_rule"]))
        core = core_duplicates(mem, cfg.somem_config().core_path, cfg.writer_metrics.core_dup_jaccard)
        row.update({k: core[k] for k in ("core_paragraphs", "core_dup_within", "core_dup_topic", "core_dup_any",
                                         "core_dup_rate")})
        if cfg.writer_metrics.citation_judge and state.get("complete"):
            units = sample_units(citation_units(mem), cfg.writer_metrics.citation_sample, cfg.run.seed)
            recs = [cites.get(f"{conv.sample_id}|{u['uid']}") for u in units]
            ok = [r for r in recs if r and r.get("status") == "ok"]
            decided = [r for r in ok if r.get("supported") is not None]
            unsupported = sum(1 for r in decided if r["supported"] is False)
            row.update(cited_statements=len(units), citations_checked=len(decided),
                       citations_unsupported=unsupported,
                       citations_no_resolvable_source=sum(1 for r in ok if r.get("verdict") == "no_resolvable_source"),
                       citations_unparsed=sum(1 for r in ok if r.get("verdict") == "unparsed"),
                       citations_pending=len(units) - len(ok),
                       wrong_citation_rate=(unsupported / len(decided)) if decided else None)
        out.append(row)
    return out


WRITER_COLUMNS = ["conversation", "build_status", "sessions_total", "sessions_written", "sessions_accepted",
                  "proposals", "rejected", "rejection_rate", "give_ups", "rejections_by_rule", "cited_statements",
                  "citations_checked", "citations_unsupported", "citations_no_resolvable_source",
                  "citations_unparsed", "citations_pending", "wrong_citation_rate", "core_paragraphs",
                  "core_dup_within", "core_dup_topic", "core_dup_any", "core_dup_rate", "writer_requests",
                  "writer_cache_hits", "writer_input_tokens", "writer_output_tokens", "writer_latency_s"]


# --------------------------------------------------------------------------- markdown

def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{100 * x:.1f}"


def _pp(x: float | None) -> str:
    return "n/a" if x is None else f"{100 * x:+.1f}"


def _num(x: Any, nd: int = 0) -> str:
    if x is None or x == "":
        return "n/a"
    return f"{float(x):,.{nd}f}"


def render_report(cfg: EvalConfig, convs: list[Conversation], rows, summary, paired, costs, writer) -> str:
    rc = cfg.report
    ci = f"{int(rc.ci * 100)}% CI"
    systems = [s for s in SYSTEMS if s in cfg.run.systems]
    cats = sorted({r["category"] for r in rows})
    L: list[str] = []
    L += ["# LoCoMo evaluation report", "",
          f"Generated {datetime.now(timezone.utc).isoformat(timespec='seconds')} from the run's recorded answers "
          "and judgments. Cells marked n/a have no recorded data.", ""]

    L += ["## Setup", "",
          f"- Data: `{cfg.run.data}`; conversations: {', '.join(c.sample_id for c in convs)} "
          f"({', '.join(f'{len(c.sessions)} sessions' for c in convs)}); categories {cfg.run.categories}"
          + (f"; first {cfg.run.limit_per_category} questions per category" if cfg.run.limit_per_category else ""),
          f"- Writer: `{cfg.llm('writer').provider}/{cfg.llm('writer').model}`; Reader (all systems): "
          f"`{cfg.llm('reader').provider}/{cfg.llm('reader').model}` at `{cfg.llm('reader').base_url}`",
          f"- Judge: `{cfg.llm('judge').provider}/{cfg.llm('judge').model}`, temperature "
          f"{cfg.judge.temperature}, the paper's LoCoMo prompt (Figure 5). The paper judged with GPT-4o-mini.",
          f"- Embeddings (dense RAG and SoMem's embedding search): `{cfg.embedding.backend}/{cfg.embedding.model}`",
          f"- RAG top-k: {cfg.rag.top_k} turns (one retrieval over Source, question as query)",
          f"- SoMem: reorganize every {cfg.somem.reorg_every_n_sessions} sessions; final reorganization "
          f"{'on' if cfg.somem.final_reorg else 'off'}; Reader interface `{cfg.somem.reader_interface}`, "
          f"max {cfg.somem.reader_max_turns} turns",
          f"- CIs: paired percentile bootstrap, {rc.bootstrap_samples:,} resamples of **questions** "
          f"(seed {rc.bootstrap_seed}). The paper resampled conversations; with "
          f"{len(convs)} conversation(s) that is not possible, and question resampling ignores within-conversation "
          "correlation, so these intervals are optimistic.", ""]

    L += ["## Accuracy (LLM-judge, %)", "",
          "| System | " + " | ".join(f"Cat {c} {CATEGORY_NAMES.get(c, '')}" for c in cats) + f" | Overall | {ci} | n |",
          "|---|" + "---|" * (len(cats) + 3)]
    for s in systems:
        cells = []
        for c in cats:
            r = next(x for x in summary if x["system"] == s and x["category"] == c)
            cells.append(f"{_pct(r['accuracy'])} ({r['n_judged']})")
        o = next(x for x in summary if x["system"] == s and x["category"] == "all")
        civ = "n/a" if o["accuracy"] is None else f"[{_pct(o['ci_low'])}, {_pct(o['ci_high'])}]"
        L.append(f"| {s} | " + " | ".join(cells) + f" | {_pct(o['accuracy'])} | {civ} | {o['n_judged']} |")
    L += ["", "Per-category cells show accuracy (judged questions). Overall accuracy is micro-averaged over questions.",
          ""]
    gaps = [x for x in summary if x["category"] == "all" and (x["n_missing"] or x["n_errors"] or x["n_unparsed"])]
    if gaps:
        L += ["**Incomplete:** " + "; ".join(
            f"{x['system']}: {x['n_missing']} missing, {x['n_errors']} errors, {x['n_unparsed']} unparsed judgments"
            for x in gaps) + ". These questions are excluded from that system's accuracy.", ""]

    if paired:
        L += [f"## Paired comparison against `{cfg.report.reference_system}`", "",
              "Difference = comparator minus reference, in percentage points, on questions both systems have a label for.",
              "", f"| Comparator | n | Both correct | Only comparator | Only {cfg.report.reference_system} | Both wrong | "
                  f"Difference (pp) | {ci} (pp) |", "|---|---|---|---|---|---|---|---|"]
        for p in paired:
            civ = "n/a" if p["diff"] is None else f"[{_pp(p['ci_low'])}, {_pp(p['ci_high'])}]"
            L.append(f"| {p['comparator']} | {p['n_paired']} | {p['both_correct']} | {p['only_comparator']} | "
                     f"{p['only_reference']} | {p['both_wrong']} | {_pp(p['diff'])} | {civ} |")
        L.append("")

    L += ["## Cost per question (Reader; judge excluded)", "",
          "Tokens and latency are as measured when each call was first made (cached replays keep the original values).",
          "", "| System | Answered | Requests | Input tokens | Output tokens | Latency (s) | Embedding requests (run) |",
          "|---|---|---|---|---|---|---|"]
    for c in costs:
        L.append(f"| {c['system']} | {c['n_answered']} | {_num(c['mean_requests'], 1)} | "
                 f"{_num(c['mean_input_tokens'])} | {_num(c['mean_output_tokens'])} | {_num(c['mean_latency_s'], 2)} | "
                 f"{_num(c['embed_requests'])} |")
    L += ["", "SoMem's memory-construction (Writer) cost is reported separately below, per conversation.", ""]

    if writer:
        L += ["## Writer metrics (SoMem)", "",
              "| Conversation | Build | Sessions accepted | Proposals | Rejection rate | Wrong-citation rate | "
              "Core paragraphs | Core duplicates | Writer requests | Writer tokens in / out |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for w in writer:
            if w.get("build_status") == "not_started":
                L.append(f"| {w['conversation']} | not started | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |")
                continue
            wc = w.get("wrong_citation_rate")
            wc_s = "n/a" if wc is None else (f"{_pct(wc)}% ({w['citations_unsupported']}/{w['citations_checked']})")
            dup = w.get("core_dup_any")
            dup_s = "n/a" if dup is None else (f"{dup} (within {w['core_dup_within']}, with Topic {w['core_dup_topic']})")
            rr = w.get("rejection_rate")
            rr_s = "n/a" if rr is None else f"{_pct(rr)}% ({w['rejected']}/{w['proposals']})"
            L.append(f"| {w['conversation']} | {w['build_status']} | {w.get('sessions_accepted', 'n/a')}/"
                     f"{w.get('sessions_written', 'n/a')} | {w.get('proposals', 'n/a')} | {rr_s} | {wc_s} | "
                     f"{w.get('core_paragraphs', 'n/a')} | {dup_s} | {_num(w.get('writer_requests'))} | "
                     f"{_num(w.get('writer_input_tokens'))} / {_num(w.get('writer_output_tokens'))} |")
        L += ["", "- Rejection rate = validator-rejected Writer proposals / proposals (session writes and reorganizations).",
              f"- Wrong-citation rate = cited statements the judge model found unsupported by their cited Source records / "
              f"statements judged (prompt `eval/prompts/citation_judge_v1.md`; our definition, not the paper's).",
              f"- Core duplicate = Core paragraph whose word set has Jaccard >= {cfg.writer_metrics.core_dup_jaccard} "
              "with another Core paragraph or a Topic paragraph.", ""]
        pend = [w for w in writer if w.get("citations_pending")]
        if pend:
            L += ["**Citation checks incomplete:** " + "; ".join(
                f"{w['conversation']}: {w['citations_pending']} pending" for w in pend) + ".", ""]

    L += ["## Caveats", "",
          "- Single run per system; intervals reflect question sampling only, not run-to-run variability.",
          "- The judge model differs from the paper's (GPT-4o-mini), so absolute accuracies are not comparable to "
          "the paper's tables." if "gpt-4o-mini" not in cfg.judge.model.lower() else
          "- Judge model name matches the paper's; provider-side model versions may still differ.",
          "- `somem_no_topic` is SoMem's Reader over the same Source with Topic (and the Topic-derived Timeline, "
          "Graph and Recent views) absent: the paper's \"w/o Topic\" condition (\"restricts the Reader to Source records\").",
          "- Full Context, BM25 RAG and Dense RAG answer with `eval/prompts/answer_v1.md` (ours); SoMem uses its "
          "own Reader prompt.", ""]
    return "\n".join(L)


def write_outputs(run_dir: Path, cfg: EvalConfig, convs: list[Conversation]) -> dict[str, Path]:
    run_dir = Path(run_dir)
    rows = result_rows(run_dir, cfg, convs)
    summary, paired, costs = summary_rows(rows, cfg), paired_rows(rows, cfg), cost_rows(rows, cfg)
    writer = writer_metric_rows(run_dir, cfg, convs)
    paths = {name: run_dir / name for name in ("results.csv", "summary.csv", "paired.csv", "costs.csv",
                                               "writer_metrics.csv", "report.md")}
    _write_csv(paths["results.csv"], rows, RESULT_COLUMNS)
    _write_csv(paths["summary.csv"], summary, list(summary[0]) if summary else ["system"])
    _write_csv(paths["paired.csv"], paired, list(paired[0]) if paired else ["comparator"])
    _write_csv(paths["costs.csv"], costs, list(costs[0]) if costs else ["system"])
    _write_csv(paths["writer_metrics.csv"], writer, WRITER_COLUMNS)
    paths["report.md"].write_text(render_report(cfg, convs, rows, summary, paired, costs, writer), encoding="utf-8")
    return paths
