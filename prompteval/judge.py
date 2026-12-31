import json

from .task import Usage

_client = None


def _get_client():
    global _client
    if _client is None:
        from openai import AsyncOpenAI

        _client = AsyncOpenAI()
    return _client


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
        score = json.loads(response.output_text)["score"]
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
