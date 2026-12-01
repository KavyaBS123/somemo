"""Evaluation orchestration with checkpoint/resume.

Run directory layout::

    <run>/run_config.json          resolved config + fingerprint (resume refuses a changed fingerprint)
    <run>/answers.jsonl            one line per (conversation, system, question) answer attempt
    <run>/judgments.jsonl          one line per judged answer
    <run>/citations.jsonl          one line per citation-support judgment (Writer metric)
    <run>/calls.jsonl              every LLM call: role, context, cached?, tokens, latency
    <run>/workspaces/<conv>/somem/mem        SoMem workspace (Writer output)
    <run>/workspaces/<conv>/somem/mem.ckpt   snapshot after the last completed session
    <run>/workspaces/<conv>/source_only/mem  same Source, empty Topic (RAG index + Topic-masked Reader)
    <run>/results.csv, summary.csv, paired.csv, writer_metrics.csv, report.md

Resume = rerun the same command. Finished answers/judgments are skipped; the SoMem build restarts from its
last snapshot. Every LLM reply is in the persistent cache, so nothing already paid for is requested again.
"""
from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path
from typing import Any, Callable

from opensomem.llm import LLMClient, LLMError
from opensomem.search import HashingEmbedder, HTTPEmbedder, set_embedder_factory
from opensomem.system import SoMem
from opensomem.tools import ReadOnlyTools

from . import judge as J
from .config import SYSTEMS, EvalConfig
from .llmcache import EvalLLMClient
from .locomo import Conversation, Question, load_locomo, render_records, render_transcript, select_questions, \
    session_messages
from .transport import CountingTransport, HTTPTransport, QuotaExhausted, RetryingTransport
from .writer_metrics import citation_units, citation_user_message, sample_units

BUILD_STATE = ".somem/eval_build.json"   # inside the workspace, so it is snapshotted with it


class ConfigMismatch(RuntimeError):
    pass


# --------------------------------------------------------------------------- storage

class JsonlStore:
    """Append-only JSONL keyed by ``key``; the last record per key wins. Tolerates a torn last line."""

    def __init__(self, path: Path):
        self.path = path
        self.records: dict[str, dict[str, Any]] = {}
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                self.records[rec["key"]] = rec

    def append(self, rec: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        self.records[rec["key"]] = rec

    def done(self, key: str) -> bool:
        r = self.records.get(key)
        return r is not None and r.get("status", "ok") == "ok"


def qkey(conv: str, system: str, qid: str) -> str:
    return f"{conv}|{system}|{qid}"


class _NoLLM(LLMClient):
    """Writer stand-in for workspaces that must never call a model."""

    def __init__(self):
        from opensomem.config import LLMConfig
        super().__init__(LLMConfig(provider="scripted", model="none"), script=[])

    def complete(self, system, messages):
        raise LLMError("this workspace has no Writer")


# --------------------------------------------------------------------------- harness

class Harness:
    def __init__(self, cfg: EvalConfig, run_dir: Path | str, *, llm_transport: Callable | None = None,
                 embed_transport: Callable | None = None, sleep: Callable[[float], None] = time.sleep,
                 log: Callable[[str], None] = print, force_config: bool = False):
        self.cfg, self.run_dir, self.log, self.sleep = cfg, Path(run_dir), log, sleep
        self.force_config = force_config
        q = cfg.quota
        self.llm_transport = CountingTransport(llm_transport) if llm_transport else \
            HTTPTransport(fatal_patterns=q.fatal_patterns, max_retry_after_s=q.max_retry_after_s,
                          daily_patterns=q.daily_patterns, transient_patterns=q.transient_patterns)
        base_embed = CountingTransport(embed_transport) if embed_transport else \
            HTTPTransport(fatal_patterns=q.fatal_patterns, max_retry_after_s=q.max_retry_after_s,
                          daily_patterns=q.daily_patterns, transient_patterns=q.transient_patterns)
        self.embed_counter = base_embed
        self.embed_transport = RetryingTransport(base_embed, max_retries=cfg.embedding.max_retries, sleep=sleep)
        self.context: dict[str, Any] = {}
        cache = Path(cfg.run.cache_dir) / "llm"
        mk = lambda role: EvalLLMClient(cfg.llm(role), cache_dir=cache, role=role, seed=cfg.run.seed,
                                        transport=self.llm_transport, call_log=self._log_call, sleep=sleep)
        self.writer, self.reader, self.judge = mk("writer"), mk("reader"), mk("judge")
        self.answers = JsonlStore(self.run_dir / "answers.jsonl")
        self.judgments = JsonlStore(self.run_dir / "judgments.jsonl")
        self.citations = JsonlStore(self.run_dir / "citations.jsonl")

    # ------------------------------------------------------------------ plumbing
    def _log_call(self, call: dict[str, Any]) -> None:
        with (self.run_dir / "calls.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"ts": round(time.time(), 3), **self.context, **call}, ensure_ascii=False) + "\n")

    def _embedder(self, ecfg):
        if ecfg.backend == "hashing":
            return HashingEmbedder(ecfg.dims)
        return HTTPEmbedder(ecfg, transport=self.embed_transport)

    def _check_run_config(self) -> None:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        path = self.run_dir / "run_config.json"
        fp = self.cfg.fingerprint()
        if path.exists():
            old = json.loads(path.read_text(encoding="utf-8"))
            if old.get("fingerprint") != fp and not self.force_config:
                raise ConfigMismatch(
                    f"{self.run_dir} was started with a different configuration (fingerprint "
                    f"{old.get('fingerprint')} vs {fp}: models, prompts, retrieval or SoMem settings changed). "
                    "Use a new run directory, or --force-config to mix them knowingly.")
        path.write_text(json.dumps({"fingerprint": fp, "config": self.cfg.to_dict()}, indent=1), encoding="utf-8")

    # ------------------------------------------------------------------ run
    def run(self) -> None:
        errs = self.cfg.validate()
        if errs:
            raise ValueError("invalid eval config:\n" + "\n".join(f"- {e}" for e in errs))
        self._check_run_config()
        convs = load_locomo(self.cfg.run.data, self.cfg.run.conversations, self.cfg.run.categories)
        set_embedder_factory(self._embedder)
        try:
            for conv in convs:
                self._run_conversation(conv)
        finally:
            set_embedder_factory(None)
            from .report import write_outputs
            write_outputs(self.run_dir, self.cfg, convs)

    def _run_conversation(self, conv: Conversation) -> None:
        systems = [s for s in SYSTEMS if s in self.cfg.run.systems]
        questions = select_questions(conv, self.cfg.run.limit_per_category)
        self.log(f"[{conv.sample_id}] {len(conv.sessions)} sessions, {len(questions)} questions, systems: "
                 f"{', '.join(systems)}")
        source_only = None
        if {"bm25_rag", "dense_rag", "somem_no_topic"} & set(systems):
            source_only = self._build_source_only(conv)
        for system in [s for s in systems if s != "somem"]:
            self._answer_all(conv, system, questions, source_only)
        if "somem" in systems:
            sm = self._build_somem(conv)
            self._answer_all(conv, "somem", questions, sm)
            if self.cfg.writer_metrics.citation_judge:
                self._judge_citations(conv, sm)

    # ------------------------------------------------------------------ workspaces
    def _ws_dir(self, conv: Conversation, kind: str) -> Path:
        return self.run_dir / "workspaces" / conv.sample_id / kind

    def _build_source_only(self, conv: Conversation) -> SoMem:
        base = self._ws_dir(conv, "source_only")
        mem, done = base / "mem", base / "complete"
        scfg = self.cfg.somem_config()
        if not done.exists():  # deterministic and LLM-free: rebuild from scratch if incomplete
            if mem.exists():
                shutil.rmtree(mem)
            sm = SoMem(mem, scfg, writer_client=_NoLLM(), reader_client=self.reader)
            for s in conv.sessions:
                sm.runtime.ingest_source(session_messages(s), s.date, ingested=s.observed)
            done.write_text("ok\n")
        return SoMem(mem, scfg, writer_client=_NoLLM(), reader_client=self.reader)

    def _build_somem(self, conv: Conversation) -> SoMem:
        base = self._ws_dir(conv, "somem")
        mem, ckpt = base / "mem", base / "mem.ckpt"
        scfg = self.cfg.somem_config()
        state_path = mem / BUILD_STATE
        if state_path.exists() and json.loads(state_path.read_text()).get("complete"):
            return SoMem(mem, scfg, writer_client=self.writer, reader_client=self.reader)
        self._restore(mem, ckpt)
        sm = SoMem(mem, scfg, writer_client=self.writer, reader_client=self.reader)
        state = json.loads(state_path.read_text()) if state_path.exists() else {"sessions": [], "complete": False}
        n_done = sm.ws.source.session_count()
        if n_done != len(state["sessions"]):
            raise RuntimeError(f"{mem}: snapshot has {n_done} Source sessions but {len(state['sessions'])} recorded")
        if n_done:
            self.log(f"[{conv.sample_id}] resuming SoMem build after session {n_done}/{len(conv.sessions)}")
        for s in conv.sessions[n_done:]:
            self.context = {"conversation": conv.sample_id, "phase": "write", "session": s.index}
            mark = self.writer.mark()
            rep = sm.ingest(session_messages(s), s.date, ingested=s.observed)
            st = self.writer.since(mark)
            state["sessions"].append({
                "session": s.index, "accepted": rep.write.accepted, "attempts": rep.write.attempts,
                "rejections": len(rep.write.rejections), "stopped": rep.write.stopped,
                "reorganized": None if rep.reorganized is None else rep.reorganized.accepted, **st.as_dict()})
            self.log(f"[{conv.sample_id}] session {s.index}/{len(conv.sessions)} written "
                     f"(accepted={rep.write.accepted}, attempts={rep.write.attempts}, calls={st.requests}, "
                     f"cached={st.cache_hits})")
            self._save_build_state(state_path, state)
            self._snapshot(mem, ckpt)
        if self.cfg.somem.final_reorg and not state.get("final_reorg"):
            self.context = {"conversation": conv.sample_id, "phase": "final_reorg"}
            mark = self.writer.mark()
            out = sm.reorganize(all_files=True)
            state["final_reorg"] = {"accepted": out.accepted, **self.writer.since(mark).as_dict()}
        state["complete"] = True
        self._save_build_state(state_path, state)
        self._snapshot(mem, ckpt)
        return SoMem(mem, scfg, writer_client=self.writer, reader_client=self.reader)

    @staticmethod
    def _save_build_state(path: Path, state: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=1), encoding="utf-8")
        os.replace(tmp, path)

    @staticmethod
    def _snapshot(mem: Path, ckpt: Path) -> None:
        tmp, old = ckpt.with_name(ckpt.name + ".tmp"), ckpt.with_name(ckpt.name + ".old")
        for p in (tmp, old):
            if p.exists():
                shutil.rmtree(p)
        shutil.copytree(mem, tmp, symlinks=True)
        if ckpt.exists():
            os.replace(ckpt, old)
        os.replace(tmp, ckpt)
        if old.exists():
            shutil.rmtree(old)

    @staticmethod
    def _restore(mem: Path, ckpt: Path) -> None:
        old, tmp = ckpt.with_name(ckpt.name + ".old"), ckpt.with_name(ckpt.name + ".tmp")
        if not ckpt.exists() and old.exists():      # crashed between the two renames
            os.replace(old, ckpt)
        if tmp.exists():
            shutil.rmtree(tmp)
        if mem.exists():
            shutil.rmtree(mem)
        if ckpt.exists():
            shutil.copytree(ckpt, mem, symlinks=True)

    # ------------------------------------------------------------------ answering
    def _answer_all(self, conv: Conversation, system: str, questions: list[Question], ws: SoMem | None) -> None:
        todo = [q for q in questions if not (self.answers.done(qkey(conv.sample_id, system, q.qid))
                                            and self.judgments.done(qkey(conv.sample_id, system, q.qid)))]
        if not todo:
            return
        self.log(f"[{conv.sample_id}] {system}: {len(todo)} questions to answer/judge")
        reader = None
        if system in ("somem", "somem_no_topic"):
            reader = ws.reader()
        tools = ReadOnlyTools(ws.ws.root, ws.cfg, ws.ws.meta / "cache") if system in ("bm25_rag", "dense_rag") else None
        for q in todo:
            key = qkey(conv.sample_id, system, q.qid)
            if not self.answers.done(key):
                rec = self._answer_one(conv, system, q, reader, tools)
                self.answers.append(rec)
                if rec["status"] != "ok":
                    continue
            self._judge_one(key, q, self.answers.records[key])

    def _answer_one(self, conv: Conversation, system: str, q: Question, reader, tools) -> dict[str, Any]:
        key = qkey(conv.sample_id, system, q.qid)
        self.context = {"conversation": conv.sample_id, "system": system, "qid": q.qid, "phase": "answer"}
        mark, emb0, t0 = self.reader.mark(), self.embed_counter.requests, time.perf_counter()
        rec: dict[str, Any] = {"key": key, "conversation": conv.sample_id, "system": system, "qid": q.qid,
                               "category": q.category, "question": q.question, "gold": q.answer}
        try:
            if system == "full_context":
                rec.update(self._answer_from_records(q, render_transcript(conv)))
            elif system in ("bm25_rag", "dense_rag"):
                search = tools.bm25_search if system == "bm25_rag" else tools.embedding_search
                hits = search(q.question, path_filter="source/", top_k=self.cfg.rag.top_k)
                ids = [h["id"] for h in hits]
                rec["retrieved"] = ids
                rec.update(self._answer_from_records(q, render_records(conv, ids)))
            else:
                res = reader.ask(q.question)
                rec.update(answer=res.answer, raw=None, evidence=res.evidence, reader_turns=res.turns,
                           reader_stopped=res.stopped)
            rec["status"] = "ok"
        except QuotaExhausted:
            raise
        except LLMError as exc:
            if self.cfg.run.on_error == "stop":
                raise
            rec.update(status="error", error=str(exc)[:1000])
            self.log(f"  ! {key}: {exc}")
        rec.update(self.reader.since(mark).as_dict())
        rec["embed_requests"] = self.embed_counter.requests - emb0
        rec["wall_s"] = round(time.perf_counter() - t0, 3)
        return rec

    def _answer_from_records(self, q: Question, records: str) -> dict[str, Any]:
        user = f"# Conversation records\n{records or '(no records retrieved)'}\n\n# Question\n{q.question}"
        raw = self.reader.complete(J.ANSWER_SYSTEM, [{"role": "user", "content": user}])
        return {"answer": J.parse_answer(raw), "raw": raw}

    def _judge_one(self, key: str, q: Question, ans: dict[str, Any]) -> None:
        if self.judgments.done(key):
            return
        conv, system = ans["conversation"], ans["system"]
        self.context = {"conversation": conv, "system": system, "qid": q.qid, "phase": "judge"}
        mark = self.judge.mark()
        rec: dict[str, Any] = {"key": key}
        try:
            raw = self.judge.complete("", [{"role": "user", "content": J.judge_prompt(q.question, q.answer,
                                                                                       ans.get("answer", ""))}])
            rec.update(label=J.parse_label(raw), raw=raw, status="ok")
        except QuotaExhausted:
            raise
        except LLMError as exc:
            if self.cfg.run.on_error == "stop":
                raise
            rec.update(status="error", error=str(exc)[:1000])
        rec.update(self.judge.since(mark).as_dict("judge_"))
        self.judgments.append(rec)

    # ------------------------------------------------------------------ citations
    def _judge_citations(self, conv: Conversation, sm: SoMem) -> None:
        root = sm.ws.root
        units = sample_units(citation_units(root), self.cfg.writer_metrics.citation_sample, self.cfg.run.seed)
        todo = [u for u in units if not self.citations.done(f"{conv.sample_id}|{u['uid']}")]
        if todo:
            self.log(f"[{conv.sample_id}] citation checks: {len(todo)} of {len(units)} statements to judge")
        for u in todo:
            key = f"{conv.sample_id}|{u['uid']}"
            rec: dict[str, Any] = {"key": key, "conversation": conv.sample_id, **u}
            msg = citation_user_message(root, u)
            if msg is None:
                rec.update(status="ok", supported=False, verdict="no_resolvable_source")
                self.citations.append(rec)
                continue
            self.context = {"conversation": conv.sample_id, "phase": "citation", "uid": u["uid"]}
            mark = self.judge.mark()
            try:
                raw = self.judge.complete(J.CITATION_SYSTEM, [{"role": "user", "content": msg}])
                sup = J.parse_supported(raw)
                rec.update(status="ok", supported=sup, verdict="judged" if sup is not None else "unparsed", raw=raw)
            except QuotaExhausted:
                raise
            except LLMError as exc:
                if self.cfg.run.on_error == "stop":
                    raise
                rec.update(status="error", error=str(exc)[:1000])
            rec.update(self.judge.since(mark).as_dict("judge_"))
            self.citations.append(rec)
