import types

import pytest

from prompteval import judge_score
import prompteval.judge as judge_mod


def _fake_client(text):
    async def create(**kwargs):
        return types.SimpleNamespace(
            output_text=text,
            usage=types.SimpleNamespace(input_tokens=3, output_tokens=2, total_tokens=5),
        )
    return types.SimpleNamespace(responses=types.SimpleNamespace(create=create))


async def test_judge_score_parses_and_rejects_out_of_range(monkeypatch):
    monkeypatch.setattr(judge_mod, "_get_client", lambda: _fake_client('{"score": 4}'))
    score, usage = await judge_score("rubric", email="e", actual="a")
    assert score == 4 and usage.total_tokens == 5

    monkeypatch.setattr(judge_mod, "_get_client", lambda: _fake_client('{"score": 9}'))
    with pytest.raises(ValueError):
        await judge_score("rubric", email="e")


def test_judge_client_not_reused_across_event_loops(monkeypatch):
    import asyncio

    import openai

    from test_cli import _LoopBoundClient

    _LoopBoundClient.instances = []
    monkeypatch.setattr(openai, "AsyncOpenAI", _LoopBoundClient)
    monkeypatch.setattr(judge_mod, "_client", None, raising=False)
    assert asyncio.run(judge_score("r", a="b"))[0] == 4
    assert asyncio.run(judge_score("r", a="b"))[0] == 4  # new loop: must not raise


@pytest.mark.parametrize("text", [
    '```json\n{"score": 3}\n```',
    '```\n{"score": 3}\n```',
    '  ```JSON\n{"score": 3}```  ',
])
async def test_judge_strips_markdown_fence(monkeypatch, text):
    monkeypatch.setattr(judge_mod, "_get_client", lambda: _fake_client(text))
    score, _ = await judge_score("rubric", answer="a")
    assert score == 3
