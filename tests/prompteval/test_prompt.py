from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from prompteval import load_prompt

PROMPTS = Path(__file__).resolve().parents[2] / "prompts"


def test_load_email_prompt_v1():
    p = load_prompt(PROMPTS / "support_classifier_v1_balanced.yaml")
    assert p.version_id == "support_classifier_v1_balanced"
    assert isinstance(p.few_shot_examples[0].output["category"], str)


def test_load_prompt_missing_key_raises(tmp_path):
    f = tmp_path / "p.yaml"
    f.write_text(
        yaml.safe_dump(
            {"version_id": "x", "created_at": "2026", "description": "d", "system_prompt": "s"}
        )
    )
    with pytest.raises(ValidationError):
        load_prompt(f)
