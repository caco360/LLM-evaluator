import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path

from .runner import CaseResult
from .summary import RunSummary


def load_baseline(path: Path) -> dict[str, RunSummary]:
    path = Path(path)
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {k: RunSummary.model_validate(v) for k, v in data.items()}


def save_baseline(path: Path, summaries: list[RunSummary]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {s.task: s.model_dump() for s in sorted(summaries, key=lambda s: s.task)}
    path.write_text(
        json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    task TEXT NOT NULL,
    prompt_version TEXT,
    model TEXT,
    dataset TEXT,
    created_at TEXT,
    metrics_json TEXT
);
CREATE TABLE IF NOT EXISTS case_results (
    run_id TEXT NOT NULL,
    case_id TEXT NOT NULL,
    status TEXT,
    output_json TEXT,
    scores_json TEXT,
    usage_json TEXT,
    latency_ms REAL,
    error TEXT
);
CREATE INDEX IF NOT EXISTS idx_runs_task ON runs(task, created_at);
CREATE INDEX IF NOT EXISTS idx_case_run ON case_results(run_id);
"""


class HistoryDB:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        conn = self._conn()
        try:
            with conn:
                conn.executescript(_SCHEMA)
        finally:
            conn.close()

    def _conn(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path)

    def add(self, summary: RunSummary, results: list[CaseResult]) -> str:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        run_id = f"{summary.task}_{stamp}_{uuid.uuid4().hex[:8]}"
        conn = self._conn()
        try:
            with conn:
                conn.execute(
                    "INSERT INTO runs VALUES (?,?,?,?,?,?,?)",
                    (
                        run_id,
                        summary.task,
                        summary.prompt_version,
                        summary.model,
                        summary.dataset,
                        summary.created_at,
                        json.dumps(summary.metrics, default=str),
                    ),
                )
                conn.executemany(
                    "INSERT INTO case_results VALUES (?,?,?,?,?,?,?,?)",
                    [
                        (
                            run_id,
                            r.case_id,
                            r.status,
                            json.dumps(r.output, default=str),
                            json.dumps(r.scores, default=str),
                            json.dumps(r.usage.model_dump(), default=str),
                            r.latency_ms,
                            r.error,
                        )
                        for r in results
                    ],
                )
        finally:
            conn.close()
        return run_id

    def runs(self, task: str, limit: int = 10) -> list[RunSummary]:
        conn = self._conn()
        try:
            rows = conn.execute(
                "SELECT r.task, r.prompt_version, r.model, r.dataset, r.created_at, "
                "r.metrics_json, "
                "(SELECT COUNT(*) FROM case_results c WHERE c.run_id=r.run_id), "
                "(SELECT COUNT(*) FROM case_results c "
                "WHERE c.run_id=r.run_id AND c.status='success') "
                "FROM runs r WHERE r.task=? "
                "ORDER BY r.created_at DESC, r.rowid DESC LIMIT ?",
                (task, limit),
            ).fetchall()
        finally:
            conn.close()
        out = []
        for t, pv, m, d, ca, mj, total, ok in rows:
            out.append(
                RunSummary(
                    task=t, prompt_version=pv, model=m, dataset=d, created_at=ca,
                    total_cases=total, success_count=ok, metrics=json.loads(mj),
                )
            )
        return out
