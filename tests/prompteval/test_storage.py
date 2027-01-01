from prompteval.runner import CaseResult
from prompteval.storage import HistoryDB, load_baseline, save_baseline
from prompteval.summary import RunSummary
from prompteval.task import Usage


def summ(task="t", v="v1", acc=0.9, created="2026-01-01T00:00:00+00:00") -> RunSummary:
    return RunSummary(
        task=task, prompt_version=v, model="m", dataset="d", created_at=created,
        total_cases=2, success_count=1, metrics={"acc": acc, "error_rate": 0.5},
    )


def test_baseline_roundtrip_and_missing_file(tmp_path):
    p = tmp_path / "sub" / "baseline.json"
    assert load_baseline(p) == {}
    save_baseline(p, [summ("b"), summ("a", acc=0.8)])
    loaded = load_baseline(p)
    assert list(loaded) == ["a", "b"]
    assert loaded["a"] == summ("a", acc=0.8)
    assert p.read_text(encoding="utf-8").startswith("{\n")


def test_history_add_and_list(tmp_path):
    db = HistoryDB(tmp_path / "nested" / "h.db")
    results = [
        CaseResult(case_id="1", status="success", output={"x": 1}, scores={"acc": 1.0},
                   usage=Usage(input_tokens=1, output_tokens=2, total_tokens=3), latency_ms=5.0),
        CaseResult(case_id="2", status="error", error="Boom: bad"),
    ]
    r1 = db.add(summ(created="2026-01-01T00:00:00+00:00"), results)
    r2 = db.add(summ(v="v2", acc=0.7, created="2026-01-02T00:00:00+00:00"), results)
    db.add(summ(task="other"), [])
    assert r1 != r2
    runs = db.runs("t")
    assert [r.prompt_version for r in runs] == ["v2", "v1"]  # newest first
    assert runs[0].metrics["acc"] == 0.7
    assert len(db.runs("t", limit=1)) == 1
    assert (runs[0].total_cases, runs[0].success_count) == (2, 1)
    assert db.runs("nope") == []
