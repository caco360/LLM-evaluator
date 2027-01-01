from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


class FewShot(BaseModel):
    input: str
    output: dict[str, Any]


class PromptConfig(BaseModel):
    version_id: str
    created_at: str
    description: str
    model: str
    system_prompt: str
    few_shot_examples: list[FewShot] = Field(default_factory=list)


def load_prompt(path: str | Path) -> PromptConfig:
    with Path(path).open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return PromptConfig.model_validate(data)
