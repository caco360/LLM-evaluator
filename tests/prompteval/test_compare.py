from prompteval.compare import Finding, compare, overall_status
from prompteval.summary import RunSummary
from prompteval.task import Metric

METRICS = {
    "acc": Metric(higher_is_better=True, warn=0.03, critical=0.08),
    "avg_latency_ms": Metric(higher_is_better=False, warn=500, critical=1500),
}


def summ(**metrics: float) -> RunSummary:
    return RunSummary(
        task="t",
        prompt_version="v1",
        model="m",
        dataset="d",
        created_at="2026-01-01T00:00:00+00:00",
        total_cases=10,
        success_count=10,
        metrics=metrics,
    )


def levels(findings):
    return {f.metric: f.level for f in findings}


def test_compare_levels():
    base = summ(acc=0.90, avg_latency_ms=1000)
    assert levels(compare(base, summ(acc=0.86, avg_latency_ms=1000), METRICS))["acc"] == "warning"
    assert levels(compare(base, summ(acc=0.80, avg_latency_ms=1000), METRICS))["acc"] == "critical"
    assert levels(compare(base, summ(acc=0.95, avg_latency_ms=1000), METRICS))["acc"] == "ok"
    f = compare(base, summ(acc=0.90, avg_latency_ms=1600), METRICS)
    assert levels(f)["avg_latency_ms"] == "warning"
    lat = [x for x in f if x.metric == "avg_latency_ms"][0]
    assert lat.delta == 600 and lat.baseline == 1000 and lat.candidate == 1600 and lat.task == "t"


def test_compare_new_and_missing_metric():
    base = summ(acc=0.9, old=1.0, extra=2.0)
    cand = summ(acc=0.9, fresh=0.5, extra=2.0)
    f = {x.metric: x for x in compare(base, cand, METRICS)}
    assert f["old"].level == "missing" and f["old"].candidate is None and f["old"].delta is None
    assert f["fresh"].level == "new" and f["fresh"].baseline is None and f["fresh"].delta is None
    assert f["extra"].level == "ok"  # no rule: info only
    assert f["acc"].level == "ok"


def test_compare_no_baseline_returns_empty():
    assert compare(None, summ(acc=0.9), METRICS) == []


def test_overall_status():
    ok = Finding(task="t", metric="a", baseline=1, candidate=1, delta=0, level="ok")
    warn = ok.model_copy(update={"level": "warning"})
    crit = ok.model_copy(update={"level": "critical"})
    new = ok.model_copy(update={"level": "new"})
    assert overall_status({"a": None}) == "PASS"
    assert overall_status({}) == "PASS"
    assert overall_status({"a": [ok, new], "b": None}) == "PASS"
    assert overall_status({"a": [ok, warn], "b": [ok]}) == "WARNING"
    assert overall_status({"a": [warn], "b": [crit]}) == "CRITICAL"
