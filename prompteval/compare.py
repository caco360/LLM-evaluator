from typing import Literal

from pydantic import BaseModel

from .summary import RunSummary
from .task import Metric

Level = Literal["ok", "warning", "critical", "new", "missing"]
_EPS = 1e-9


class Finding(BaseModel):
    task: str
    metric: str
    baseline: float | None
    candidate: float | None
    delta: float | None
    level: Level


def compare(
    baseline: RunSummary | None, candidate: RunSummary, metrics: dict[str, Metric]
) -> list[Finding]:
    """Compare candidate to baseline. No baseline -> no findings."""
    if baseline is None:
        return []
    names = list(baseline.metrics) + [
        n for n in candidate.metrics if n not in baseline.metrics
    ]
    findings: list[Finding] = []
    for name in names:
        b = baseline.metrics.get(name)
        c = candidate.metrics.get(name)
        if b is None:
            level: Level = "new"
        elif c is None:
            level = "missing"
        else:
            level = "ok"
            rule = metrics.get(name)
            if rule is not None:
                bad = (b - c) if rule.higher_is_better else (c - b)
                if bad >= rule.critical - _EPS:
                    level = "critical"
                elif bad >= rule.warn - _EPS:
                    level = "warning"
        delta = (c - b) if b is not None and c is not None else None
        findings.append(
            Finding(
                task=candidate.task,
                metric=name,
                baseline=b,
                candidate=c,
                delta=delta,
                level=level,
            )
        )
    return findings


def overall_status(
    findings_by_task: dict[str, list[Finding] | None],
) -> Literal["PASS", "WARNING", "CRITICAL"]:
    levels = {f.level for fs in findings_by_task.values() for f in (fs or [])}
    if "critical" in levels:
        return "CRITICAL"
    if "warning" in levels:
        return "WARNING"
    return "PASS"
