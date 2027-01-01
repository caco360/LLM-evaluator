import asyncio
import json
import re

from .task import Usage

# (event loop, client). The client's HTTP pool is bound to the loop it first ran
# on, so a client is only reused within the same running loop.
_client = None

_FENCE = re.compile(r"^\s*```[A-Za-z]*\s*(.*?)\s*```\s*$", re.DOTALL)


def _get_client():
    global _client
    loop = asyncio.get_running_loop()
    if _client is None or _client[0] is not loop:
        from openai import AsyncOpenAI

        _client = (loop, AsyncOpenAI())
    return _client[1]


def _strip_fence(text: str) -> str:
    m = _FENCE.match(text)
    return m.group(1) if m else text


async def judge_score(
    rubric: str, *, model: str = "gpt-4o-mini", **fields: str
) -> tuple[int, Usage]:
    labelled = "\n\n".join(f"{k}:\n{v}" for k, v in fields.items())
    prompt = (
        f"{rubric}\n\n"
        'Return only valid JSON with this exact shape: {"score": 1}\n'
        "The score must be an integer from 1 to 5. No explanations, no markdown.\n\n"
        f"{labelled}"
    )
    response = await _get_client().responses.create(model=model, input=prompt)
    try:
        score = json.loads(_strip_fence(response.output_text))["score"]
    except (json.JSONDecodeError, KeyError, TypeError) as e:
        raise ValueError(f"Judge returned invalid JSON: {response.output_text!r}") from e
    if isinstance(score, bool) or not isinstance(score, int) or not 1 <= score <= 5:
        raise ValueError(f"Judge score out of range 1-5: {score!r}")
    u = response.usage
    usage = Usage(
        input_tokens=u.input_tokens,
        output_tokens=u.output_tokens,
        total_tokens=u.total_tokens,
    )
    return score, usage
