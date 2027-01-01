from datetime import datetime, timezone

from pydantic import BaseModel

from .prompt import PromptConfig
from .runner import CaseResult
from .task import Metric, Task

BUILTIN_METRICS: dict[str, Metric] = {
    "error_rate": Metric(higher_is_better=False, warn=0.05, critical=0.15),
    "avg_latency_ms": Metric(higher_is_better=False, warn=500, critical=1500),
    "total_tokens": Metric(higher_is_better=False, warn=1000, critical=3000),
}


class RunSummary(BaseModel):
    task: str
    prompt_version: str
    model: str
    dataset: str
    created_at: str
    total_cases: int
    success_count: int
    metrics: dict[str, float]


def summarize(
    task: Task, prompt: PromptConfig, dataset: str, results: list[CaseResult]
) -> RunSummary:
    ok = [r for r in results if r.status == "success"]
    total = len(results)
    metrics: dict[str, float] = {}
    for name in task.metrics:
        vals = [r.scores[name] for r in ok if name in r.scores]
        if vals:
            metrics[name] = sum(vals) / len(vals)
    metrics["error_rate"] = (total - len(ok)) / total if total else 0.0
    metrics["avg_latency_ms"] = (
        sum(r.latency_ms for r in results) / total if total else 0.0
    )
    metrics["total_tokens"] = float(sum(r.usage.total_tokens for r in results))
    return RunSummary(
        task=task.name,
        prompt_version=prompt.version_id,
        model=prompt.model,
        dataset=dataset,
        created_at=datetime.now(timezone.utc).isoformat(),
        total_cases=total,
        success_count=len(ok),
        metrics=metrics,
    )
