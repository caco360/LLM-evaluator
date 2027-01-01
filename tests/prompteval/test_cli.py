import shutil
import sys
from pathlib import Path

import pytest

from prompteval import cli

FIX = Path(__file__).parent / "fixtures"


@pytest.fixture
def proj(tmp_path):
    d = tmp_path / "proj"
    shutil.copytree(FIX, d, ignore=shutil.ignore_patterns("__pycache__"))
    yield d
    sys.modules.pop("fake_tasks", None)
    if str(d) in sys.path:
        sys.path.remove(str(d))


def _use_dataset(proj, name):
    cfg = proj / "eval.yaml"
    cfg.write_text(
        cfg.read_text(encoding="utf-8").replace("cases.json", name), encoding="utf-8"
    )


def test_cli_first_run_no_baseline_exit0_and_writes_files(proj, capsys):
    out = proj / "out"
    rc = cli.main(["run", "--config", str(proj / "eval.yaml"), "--out", str(out)])
    assert rc == 0
    assert "no baseline" in (out / "comment.md").read_text(encoding="utf-8").lower()
    assert "<html" in (out / "report.html").read_text(encoding="utf-8")
    assert (proj / ".prompteval" / "history.db").exists()


def test_cli_update_baseline_then_regression_exit1(proj):
    cfg, base, out = str(proj / "eval.yaml"), str(proj / "base.json"), str(proj / "out")
    assert cli.main(["run", "--config", cfg, "--baseline", base,
                     "--update-baseline", "--out", out]) == 0
    assert Path(base).exists()
    _use_dataset(proj, "cases_half_fail.json")
    rc = cli.main(["run", "--config", cfg, "--baseline", base, "--out", out])
    assert rc == 1
    comment = (Path(out) / "comment.md").read_text(encoding="utf-8")
    assert "CRITICAL" in comment
    html = (Path(out) / "report.html").read_text(encoding="utf-8")
    assert "<b>x</b>" not in html  # autoescaped
    assert "&lt;b&gt;x" in html


def test_cli_all_errors_exit2(proj, capsys):
    _use_dataset(proj, "cases_errors.json")
    rc = cli.main(["run", "--config", str(proj / "eval.yaml"),
                   "--out", str(proj / "out")])
    assert rc == 2
    err = capsys.readouterr().err
    assert "fake" in err and "every case" in err.lower()
    assert "Traceback" not in err


def test_cli_runs_from_other_cwd(proj, tmp_path, monkeypatch):
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    rc = cli.main(["run", "--config", str(proj / "eval.yaml"), "--out", "o"])
    assert rc == 0
    assert (elsewhere / "o" / "comment.md").exists()
    assert (proj / ".prompteval" / "history.db").exists()
    assert not (elsewhere / ".prompteval").exists()


def test_cli_unknown_task_filter_exit2(proj, capsys):
    rc = cli.main(["run", "--config", str(proj / "eval.yaml"), "--task", "nope"])
    assert rc == 2


def test_load_dataset_bare_list(tmp_path):
    from prompteval import load_dataset
    p = tmp_path / "d.json"
    p.write_text('[{"id": 1}, {"id": 2}]', encoding="utf-8")
    assert load_dataset(p) == [{"id": 1}, {"id": 2}]


def test_load_dataset_cases_wrapper_ignores_other_keys(tmp_path):
    from prompteval import load_dataset
    p = tmp_path / "d.json"
    p.write_text('{"_synthetic": true, "cases": [{"id": 1}]}', encoding="utf-8")
    assert load_dataset(p) == [{"id": 1}]


@pytest.mark.parametrize("body", ['{"items": []}', "42", '{"cases": 5}'])
def test_load_dataset_bad_shape_raises(tmp_path, body):
    from prompteval import load_dataset
    p = tmp_path / "bad.json"
    p.write_text(body, encoding="utf-8")
    with pytest.raises(ValueError, match="bad.json"):
        load_dataset(p)


def test_cli_runs_with_wrapped_dataset(proj):
    import json
    cases = json.loads((proj / "cases.json").read_text(encoding="utf-8"))
    (proj / "wrapped.json").write_text(
        json.dumps({"_synthetic": True, "cases": cases}), encoding="utf-8")
    _use_dataset(proj, "wrapped.json")
    rc = cli.main(["run", "--config", str(proj / "eval.yaml"),
                   "--out", str(proj / "out")])
    assert rc == 0


def test_cli_bad_dataset_shape_exit2_no_traceback(proj, capsys):
    (proj / "bad.json").write_text('{"items": []}', encoding="utf-8")
    _use_dataset(proj, "bad.json")
    rc = cli.main(["run", "--config", str(proj / "eval.yaml"),
                   "--out", str(proj / "out")])
    assert rc == 2
    err = capsys.readouterr().err
    assert "bad.json" in err and "Traceback" not in err


class _LoopBoundClient:
    """Fake AsyncOpenAI: like httpx's pool, binds to the first loop it is used on
    and fails (as the real client does) if reused on another loop."""

    instances = []

    def __init__(self, *a, **kw):
        self.loop = None
        self.calls = 0
        _LoopBoundClient.instances.append(self)
        self.responses = self

    async def create(self, **kwargs):
        import asyncio
        import types
        loop = asyncio.get_running_loop()
        if self.loop is None:
            self.loop = loop
        elif self.loop is not loop:
            raise RuntimeError("Event loop is closed")
        self.calls += 1
        return types.SimpleNamespace(
            output_text='{"score": 4}',
            usage=types.SimpleNamespace(input_tokens=1, output_tokens=1, total_tokens=2),
        )


JUDGE_TASKS = '''
from prompteval import Metric, RunOutput, Usage, judge_score


class JudgedTask:
    def __init__(self, name):
        self.name = name
        self.metrics = {"judge": Metric(warn=0.5, critical=1.0)}

    async def run(self, prompt, case):
        return RunOutput(output={"text": case["input"]}, usage=Usage())

    async def score(self, case, output):
        s, _ = await judge_score("rubric", answer=output["text"])
        return {"judge": float(s)}


ONE = JudgedTask("one")
TWO = JudgedTask("two")
'''


def test_cli_two_judged_tasks_share_one_event_loop(proj, monkeypatch):
    import openai
    import prompteval.judge as judge_mod

    _LoopBoundClient.instances = []
    monkeypatch.setattr(openai, "AsyncOpenAI", _LoopBoundClient)
    monkeypatch.setattr(judge_mod, "_client", None, raising=False)
    (proj / "judged_tasks.py").write_text(JUDGE_TASKS, encoding="utf-8")
    (proj / "eval.yaml").write_text(
        "tasks:\n"
        "  - {name: one, task: 'judged_tasks:ONE', prompt: prompt.yaml, dataset: cases.json}\n"
        "  - {name: two, task: 'judged_tasks:TWO', prompt: prompt.yaml, dataset: cases.json}\n",
        encoding="utf-8",
    )
    try:
        rc = cli.main(["run", "--config", str(proj / "eval.yaml"),
                       "--out", str(proj / "out")])
    finally:
        sys.modules.pop("judged_tasks", None)
    assert rc == 0
    assert sum(c.calls for c in _LoopBoundClient.instances) == 8
