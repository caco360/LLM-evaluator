# prompteval

A generic regression-eval harness for LLM prompts. You supply a prompt YAML, a
dataset of cases, and a `Task` (how to call the model and how to score one
output). prompteval runs every case, aggregates metrics, compares them to a
stored baseline, and reports PASS / WARNING / CRITICAL as a PR comment plus an
HTML report.

Reuse rule: nothing project-specific lives inside `prompteval/`. Field names,
categories and scoring logic belong in the consuming project's Task.

## Task interface

```python
class Task(Protocol):
    name: str
    metrics: dict[str, Metric]   # Metric(higher_is_better=True, warn=..., critical=...)

    async def run(self, prompt: PromptConfig, case: dict) -> RunOutput: ...
    async def score(self, case: dict, output: dict) -> dict[str, float]: ...
```

`run` calls the model and returns `RunOutput(output=dict, usage=Usage)`.
`score` returns one number per metric name for that case. Built-in metrics
(error rate, latency, tokens) need no declaration; `metrics` adds or overrides
thresholds.

## Prompt YAML

Keys: `version_id`, `created_at`, `description`, `model`, `system_prompt`,
`few_shot_examples` (list of `{input, output}`).

## eval.yaml

```yaml
tasks:
  - name: my_task
    task: my_pkg.evals:MY_TASK     # module.path:ATTR, imported with the config dir on sys.path
    prompt: prompts/v1.yaml
    dataset: evals/cases.json      # see below
    concurrency: 5                 # optional, default 5
history_db: .prompteval/history.db # optional
```

All paths resolve relative to the eval.yaml file, not the CWD.

A dataset file is JSON in one of two shapes:

- a bare list: `[{"id": 1, ...}, ...]`
- an object with a `cases` list: `{"_synthetic": true, "cases": [{"id": 1, ...}]}`;
  every other top-level key is metadata and ignored.

Anything else is rejected with a message naming the file (exit code 2).
`prompteval.load_dataset(path)` does the same loading from Python.

## CLI

```
prompteval run --config eval.yaml [--baseline baseline.json] [--out DIR]
               [--update-baseline] [--task NAME]
```

Writes `DIR/comment.md` and `DIR/report.html` (default `prompteval-out`).
`--update-baseline` requires `--baseline` and rewrites it from this run.

| Exit | Meaning |
|------|---------|
| 0 | PASS or WARNING (also: no baseline yet, baseline updated) |
| 1 | CRITICAL regression |
| 2 | config/setup error, or any task where every case errored |

## Reusable GitHub workflow

Caller example (`.github/workflows/evals.yml` in another repo):

```yaml
on:
  pull_request:
    paths: ["prompts/**", "evals/**"]
jobs:
  evals:
    permissions: { contents: write, pull-requests: write }
    uses: caco360/LLM-evaluator/.github/workflows/prompteval.yml@v0.1.0
    with:
      config: evals/eval.yaml
    secrets:
      OPENAI_API_KEY: ${{ secrets.OPENAI_API_KEY }}
```

Inputs: `config` (required), `baseline` (default `evals/baseline.json`),
`python-version` (`3.11`), `requirements` (`requirements.txt`),
`prompteval-ref` (`v0.1.0`), `update-baseline` (false; commits the baseline
back when true; use it only on push-to-main runs, since a pull_request
checkout is a detached merge ref and cannot be pushed to; skipped when the eval
exits 2). The report is uploaded as artifact `prompteval-report`, and on
pull requests one comment is posted or updated.
