import argparse
import asyncio
import sys
from pathlib import Path

from dotenv import load_dotenv

from .compare import compare, overall_status
from .config import import_task, load_config, load_dataset
from .prompt import load_prompt
from .report import render_comment, render_html
from .runner import run_task
from .storage import HistoryDB, load_baseline, save_baseline
from .summary import BUILTIN_METRICS, summarize


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="prompteval")
    sub = p.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="run eval tasks and compare against a baseline")
    r.add_argument("--config", required=True, help="path to eval.yaml")
    r.add_argument("--baseline", help="baseline JSON (omit to compare against nothing)")
    r.add_argument("--out", default="prompteval-out", help="output directory")
    r.add_argument("--update-baseline", action="store_true",
                   help="write candidate summaries to --baseline")
    r.add_argument("--task", help="only run the task with this name")
    return p


def _err(msg: str) -> None:
    print(f"prompteval: {msg}", file=sys.stderr)


def _run(args) -> int:
    try:
        cfg = load_config(args.config)
    except Exception as e:
        _err(f"cannot load config {args.config}: {e}")
        return 2
    entries = [t for t in cfg.tasks if not args.task or t.name == args.task]
    if not entries:
        _err(f"no task named {args.task!r} in {args.config}")
        return 2
    if args.update_baseline and not args.baseline:
        _err("--update-baseline requires --baseline PATH")
        return 2

    baseline = load_baseline(Path(args.baseline)) if args.baseline else {}
    summaries, results_by_task, cases_by_task, findings_by_task = {}, {}, {}, {}
    history = HistoryDB(cfg.history_db)

    # Load every task up front, then run them all inside ONE event loop: async
    # clients (e.g. the judge's) bind their HTTP pool to the loop they first ran on.
    loaded = []
    for e in entries:
        try:
            task = import_task(e.task, cfg.config_dir)
            prompt = load_prompt(e.prompt)
            cases = load_dataset(e.dataset)
        except Exception as ex:
            _err(f"task {e.name!r}: setup failed: {type(ex).__name__}: {ex}")
            return 2
        loaded.append((e, task, prompt, cases))

    async def run_all():
        return [await run_task(task, prompt, cases, e.concurrency)
                for e, task, prompt, cases in loaded]

    all_results = asyncio.run(run_all())

    for (e, task, prompt, cases), results in zip(loaded, all_results):
        summary = summarize(task, prompt, e.dataset.name, results)
        history.add(summary, results)
        rules = {**BUILTIN_METRICS, **task.metrics}
        summaries[e.name] = summary
        results_by_task[e.name] = results
        cases_by_task[e.name] = cases
        findings_by_task[e.name] = compare(baseline.get(summary.task), summary, rules)

    status = overall_status(findings_by_task)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "comment.md").write_text(
        render_comment(status, findings_by_task, summaries), encoding="utf-8"
    )
    (out / "report.html").write_text(
        render_html(status, findings_by_task, summaries, results_by_task, cases_by_task),
        encoding="utf-8",
    )

    dead = [n for n, s in summaries.items() if s.success_count == 0]
    if dead:
        for n in dead:
            first = next((r.error for r in results_by_task[n] if r.error), "")
            _err(f"task {n!r}: every case errored ({summaries[n].total_cases} cases); "
                 f"first error: {first}")
        return 2
    if args.update_baseline:
        merged = {**baseline, **{s.task: s for s in summaries.values()}}
        save_baseline(Path(args.baseline), list(merged.values()))
        print(f"baseline updated: {args.baseline}")
        return 0
    print(f"prompt eval: {status} (reports in {out})")
    return 1 if status == "CRITICAL" else 0


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    args = _parser().parse_args(argv)
    if args.command == "run":
        return _run(args)
    return 2


if __name__ == "__main__":
    sys.exit(main())
