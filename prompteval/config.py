import importlib
import json
import sys
from pathlib import Path

import yaml
from pydantic import BaseModel, Field

from .task import Task


class TaskEntry(BaseModel):
    name: str
    task: str
    prompt: Path
    dataset: Path
    concurrency: int = 5


class EvalConfig(BaseModel):
    tasks: list[TaskEntry]
    history_db: Path = Field(default=Path(".prompteval/history.db"))
    config_dir: Path = Path(".")


def load_config(path: str | Path) -> EvalConfig:
    """Load eval.yaml; every path in it resolves relative to the file's directory."""
    path = Path(path).resolve()
    base = path.parent
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    cfg = EvalConfig.model_validate(data)
    cfg.config_dir = base
    cfg.history_db = base / cfg.history_db
    for t in cfg.tasks:
        t.prompt = base / t.prompt
        t.dataset = base / t.dataset
    return cfg


def import_task(spec: str, config_dir: Path) -> Task:
    """Import 'module.path:ATTR' with config_dir on sys.path."""
    if ":" not in spec:
        raise ValueError(f"task must look like 'module.path:ATTR', got {spec!r}")
    mod_name, attr = spec.split(":", 1)
    d = str(config_dir)
    if d not in sys.path:
        sys.path.append(d)  # append: never shadow installed modules
    module = importlib.import_module(mod_name)
    try:
        return getattr(module, attr)
    except AttributeError:
        raise ValueError(f"module {mod_name!r} has no attribute {attr!r}") from None


def load_dataset(path: Path) -> list[dict]:
    """Load cases from a JSON list, or from an object with a "cases" list.

    Other top-level keys of the object (metadata) are ignored.
    """
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and isinstance(data.get("cases"), list):
        return data["cases"]
    if isinstance(data, list):
        return data
    raise ValueError(
        f'{path}: dataset must be a JSON list or an object with a "cases" list'
    )
