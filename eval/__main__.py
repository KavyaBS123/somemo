"""``python -m eval {plan,run,report}`` — see eval/README.md."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import SYSTEMS, config_from_dict, load_eval_config
from .locomo import CATEGORY_NAMES, load_locomo, render_transcript, select_questions
from .transport import QuotaExhausted

EXIT_QUOTA = 75  # EX_TEMPFAIL: rerun later to resume


def cmd_plan(args) -> int:
    """Offline: what a run would cover. Makes no network calls."""
    cfg = load_eval_config(args.config)
    for e in cfg.validate():
        print(f"config warning: {e}")
    convs = load_locomo(cfg.run.data, cfg.run.conversations, cfg.run.categories)
    systems = [s for s in SYSTEMS if s in cfg.run.systems]
    total_q = 0
    for c in convs:
        qs = select_questions(c, cfg.run.limit_per_category)
        total_q += len(qs)
        by_cat = {k: sum(1 for q in qs if q.category == k) for k in sorted({q.category for q in qs})}
        chars = len(render_transcript(c))
        print(f"{c.sample_id}: {len(c.sessions)} sessions, {sum(len(s.turns) for s in c.sessions)} turns, "
              f"transcript {chars:,} chars; questions "
              + ", ".join(f"cat {k} {CATEGORY_NAMES[k]}: {v}" for k, v in by_cat.items()))
    print(f"systems: {', '.join(systems)}")
    print(f"answers to produce: {total_q * len(systems)} (+ the same number of judge calls)")
    if "somem" in systems:
        print(f"SoMem Writer: {sum(len(c.sessions) for c in convs)} session writes "
              f"(+ reorganization every {cfg.somem.reorg_every_n_sessions} sessions); each is a multi-turn agent run")
    print(f"fingerprint: {cfg.fingerprint()}")
    return 0


def cmd_run(args) -> int:
    from .harness import ConfigMismatch, Harness
    cfg = load_eval_config(args.config)
    run_dir = Path(args.run_dir)
    try:
        Harness(cfg, run_dir, force_config=args.force_config).run()
    except QuotaExhausted as exc:
        print(f"\nQuota exhausted, stopping immediately: {exc}\n"
              f"Progress is saved in {run_dir}. Rerun the same command after the quota resets to resume;\n"
              f"answers, judgments and cached LLM replies are reused.", file=sys.stderr)
        return EXIT_QUOTA
    except ConfigMismatch as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"\nDone. Report: {run_dir / 'report.md'}")
    return 0


def cmd_report(args) -> int:
    from .report import write_outputs
    run_dir = Path(args.run_dir)
    saved = json.loads((run_dir / "run_config.json").read_text())
    cfg = config_from_dict(saved["config"])
    convs = load_locomo(cfg.run.data, cfg.run.conversations, cfg.run.categories)
    paths = write_outputs(run_dir, cfg, convs)
    print("\n".join(str(p) for p in paths.values()))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m eval")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan", help="show what a run covers (offline)")
    p.add_argument("--config", required=True)
    p.set_defaults(fn=cmd_plan)
    p = sub.add_parser("run", help="run or resume an evaluation")
    p.add_argument("--config", required=True)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--force-config", action="store_true", help="resume even though the config fingerprint changed")
    p.set_defaults(fn=cmd_run)
    p = sub.add_parser("report", help="rebuild CSVs and report.md from a run directory (offline)")
    p.add_argument("--run-dir", required=True)
    p.set_defaults(fn=cmd_report)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
