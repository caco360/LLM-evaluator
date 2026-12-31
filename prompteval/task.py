from typing import Protocol

from pydantic import BaseModel

from .prompt import PromptConfig


class Usage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0


class RunOutput(BaseModel):
    output: dict
    usage: Usage


class Metric(BaseModel):
    higher_is_better: bool = True
    warn: float
    critical: float


class Task(Protocol):
    name: str
    metrics: dict[str, Metric]

    async def run(self, prompt: PromptConfig, case: dict) -> RunOutput: ...

    async def score(self, case: dict, output: dict) -> dict[str, float]: ...
