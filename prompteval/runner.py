import asyncio
import time
from typing import Literal

from pydantic import BaseModel, Field

from .prompt import PromptConfig
from .task import Task, Usage


class CaseResult(BaseModel):
    case_id: str
    status: Literal["success", "error"]
    output: dict | None = None
    scores: dict[str, float] = Field(default_factory=dict)
    usage: Usage = Field(default_factory=Usage)
    latency_ms: float = 0.0
    error: str | None = None


async def run_task(
    task: Task, prompt: PromptConfig, cases: list[dict], concurrency: int = 5
) -> list[CaseResult]:
    sem = asyncio.Semaphore(concurrency)

    async def one(case: dict) -> CaseResult:
        case_id = str(case["id"])
        async with sem:
            start = time.perf_counter()
            try:
                out = await task.run(prompt, case)
                scores = await task.score(case, out.output)
            except Exception as e:
                return CaseResult(
                    case_id=case_id,
                    status="error",
                    latency_ms=(time.perf_counter() - start) * 1000,
                    error=f"{type(e).__name__}: {e}",
                )
            return CaseResult(
                case_id=case_id,
                status="success",
                output=out.output,
                scores=scores,
                usage=out.usage,
                latency_ms=(time.perf_counter() - start) * 1000,
            )

    return list(await asyncio.gather(*(one(c) for c in cases)))
