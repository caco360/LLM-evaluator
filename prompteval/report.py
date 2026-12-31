from pathlib import Path

from jinja2 import Environment, FileSystemLoader, select_autoescape

from .compare import Finding
from .runner import CaseResult
from .summary import RunSummary

_MARK = {
    "ok": "✓", "warning": "⚠", "critical": "✗", "new": "new", "missing": "missing",
}
_LOW = 0.5


def _fmt(v: float | None) -> str:
    if v is None:
        return "-"
    return f"{v:.3f}" if abs(v) < 100 else f"{v:,.0f}"


def _delta(d: float | None) -> str:
    return "-" if d is None else f"{d:+.3f}" if abs(d) < 100 else f"{d:+,.0f}"


def render_comment(
    status: str,
    findings_by_task: dict[str, list[Finding]],
    summaries: dict[str, RunSummary],
) -> str:
    lines = [f"## Prompt eval — {status}", ""]
    for task, s in summaries.items():
        lines.append(
            f"### {task} (prompt `{s.prompt_version}`, model `{s.model}`, "
            f"{s.success_count}/{s.total_cases} cases ok)"
        )
        findings = findings_by_task.get(task) or []
        if not findings:
            lines += ["", "_no baseline — nothing to compare against yet._", ""]
            lines += ["| Metric | Candidate |", "|---|---|"]
            lines += [f"| {m} | {_fmt(v)} |" for m, v in s.metrics.items()]
            lines.append("")
            continue
        lines += ["", "| Metric | Baseline | Candidate | Delta | |", "|---|---|---|---|---|"]
        for f in findings:
            lines.append(
                f"| {f.metric} | {_fmt(f.baseline)} | {_fmt(f.candidate)} | "
                f"{_delta(f.delta)} | {_MARK[f.level]} |"
            )
        lines.append("")
    return "\n".join(lines)


def render_html(
    status: str,
    findings_by_task: dict[str, list[Finding]],
    summaries: dict[str, RunSummary],
    results_by_task: dict[str, list[CaseResult]],
    cases_by_task: dict[str, list[dict]] | None = None,
) -> str:
    env = Environment(
        loader=FileSystemLoader(Path(__file__).parent / "templates"),
        autoescape=select_autoescape(["html", "j2"], default_for_string=True),
    )
    env.filters["fmt"] = _fmt
    env.filters["delta"] = _delta
    cases_by_task = cases_by_task or {}
    sections = []
    for task, s in summaries.items():
        by_id = {str(c.get("id")): c for c in cases_by_task.get(task, [])}
        bad = []
        for r in results_by_task.get(task, []):
            low = r.status == "error" or any(v < _LOW for v in r.scores.values())
            if low:
                case = by_id.get(r.case_id, {})
                bad.append({
                    "id": r.case_id,
                    "status": r.status,
                    "error": r.error,
                    "input": case.get("input"),
                    "expected": case.get("expected"),
                    "output": r.output,
                    "scores": r.scores,
                })
        sections.append({
            "task": task,
            "summary": s,
            "findings": findings_by_task.get(task) or [],
            "bad": bad,
        })
    return env.get_template("report.html.j2").render(
        status=status, sections=sections, marks=_MARK
    )
