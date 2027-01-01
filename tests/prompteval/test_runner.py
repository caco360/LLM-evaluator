import pytest

from prompteval import PromptConfig, run_task, summarize


@pytest.fixture
def prompt():
    return PromptConfig(
        version_id="v1", created_at="2026-01-01", description="d",
        model="m", system_prompt="s",
    )


async def test_run_task_success_and_error(fake_task, prompt):
    cases = [
        {"id": 1, "input": "a", "expected": "a"},
        {"id": 2, "input": "boom", "expected": "x"},
        {"id": "3", "input": "c", "expected": "z"},
    ]
    results = await run_task(fake_task, prompt, cases, concurrency=2)
    assert [r.case_id for r in results] == ["1", "2", "3"]
    assert [r.status for r in results] == ["success", "error", "success"]
    assert "boom" in results[1].error
    assert results[1].output is None
    assert results[0].scores == {"exact": 1.0}
    assert results[0].usage.total_tokens == 2


async def test_summarize_means_and_error_rate(fake_task, prompt):
    cases = [
        {"id": 1, "input": "a", "expected": "a"},
        {"id": 2, "input": "boom", "expected": "x"},
        {"id": 3, "input": "c", "expected": "z"},
    ]
    results = await run_task(fake_task, prompt, cases)
    s = summarize(fake_task, prompt, "ds", results)
    assert s.metrics["exact"] == 0.5
    assert s.metrics["error_rate"] == pytest.approx(1 / 3)
    assert s.metrics["total_tokens"] == 4
    assert s.total_cases == 3 and s.success_count == 2
    assert s.task == "fake" and s.prompt_version == "v1" and s.dataset == "ds"


async def test_summarize_all_errors(fake_task, prompt):
    cases = [{"id": i, "input": "boom", "expected": "x"} for i in range(3)]
    results = await run_task(fake_task, prompt, cases)
    s = summarize(fake_task, prompt, "ds", results)
    assert s.success_count == 0
    assert "exact" not in s.metrics
    assert s.metrics["error_rate"] == 1.0
