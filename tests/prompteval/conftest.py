import pytest

from prompteval import Metric, PromptConfig, RunOutput, Usage


class FakeTask:
    name = "fake"

    def __init__(self):
        self.metrics = {"exact": Metric(warn=0.05, critical=0.1)}

    async def run(self, prompt: PromptConfig, case: dict) -> RunOutput:
        if case["input"] == "boom":
            raise RuntimeError("boom")
        return RunOutput(
            output={"text": case["input"]},
            usage=Usage(input_tokens=1, output_tokens=1, total_tokens=2),
        )

    async def score(self, case: dict, output: dict) -> dict[str, float]:
        return {"exact": 1.0 if output["text"] == case["expected"] else 0.0}


@pytest.fixture
def fake_task():
    return FakeTask()
