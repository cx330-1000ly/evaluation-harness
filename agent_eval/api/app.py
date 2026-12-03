"""FastAPI surface for submitting batch evaluations.

The actual run happens in a background task. Progress is persisted to
``runs/<run_id>/status.json`` on every completed task, so the API stays
stateless enough to survive a restart (completed runs remain queryable).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from agent_eval.config import PROJECT_ROOT, load_config
from agent_eval.evaluation.dataset import load_tasks
from agent_eval.evaluation.report import render_comparison
from agent_eval.evaluation.runner import find_run, list_runs, load_run, new_run_id, run_evaluation, write_status
from agent_eval.models import RunStatus

app = FastAPI(
    title="Lightweight Code Agent Eval Harness",
    version="0.1.0",
    description="Submit code-agent evaluations in batches, track progress and compare runs.",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

RUNS_ROOT = PROJECT_ROOT / "runs"
RUNS: dict[str, RunStatus] = {}


class CreateEvaluationRequest(BaseModel):
    config: str | None = Field(default=None, description="Config path, e.g. configs/react_mock.yaml")
    config_name: str | None = Field(default=None, description="Config stem, e.g. react_mock")
    task_ids: list[str] | None = None
    limit: int = 0
    workers: int | None = None


class CompareRequest(BaseModel):
    run_ids: list[str] = Field(min_length=2)


def _resolve_config(request: CreateEvaluationRequest):
    if request.config:
        path = Path(request.config)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
    elif request.config_name:
        path = PROJECT_ROOT / "configs" / f"{request.config_name}.yaml"
    else:
        path = PROJECT_ROOT / "configs" / "react_mock.yaml"
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"config not found: {path}")
    try:
        return load_config(path)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"invalid config: {exc}") from exc


def _run_dir(run_id: str) -> Path:
    try:
        return find_run(run_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"run not found: {run_id}") from exc


def _read_status(run_id: str) -> RunStatus:
    path = _run_dir(run_id) / "status.json"
    if path.exists():
        # A writer may be replacing the file at this exact moment on Windows.
        for attempt in range(8):
            try:
                return RunStatus.model_validate_json(path.read_text(encoding="utf-8"))
            except (PermissionError, json.JSONDecodeError, OSError):
                if attempt == 7:
                    break
                time.sleep(0.02)
    if run_id in RUNS:
        return RUNS[run_id]
    raise HTTPException(status_code=404, detail=f"run not found: {run_id}")


def _execute(cfg, run_id: str, request: CreateEvaluationRequest) -> None:
    try:
        run_evaluation(
            cfg,
            task_ids=request.task_ids,
            limit=request.limit,
            workers=request.workers,
            run_id=run_id,
        )
    except Exception as exc:  # noqa: BLE001
        write_status(
            RUNS_ROOT / run_id,
            RunStatus(run_id=run_id, status="failed", message="run failed", error=f"{type(exc).__name__}: {exc}"),
        )
        RUNS[run_id] = RunStatus(
            run_id=run_id, status="failed", message="run failed", error=f"{type(exc).__name__}: {exc}"
        )


@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok"}


@app.get("/api/configs")
def list_configs() -> list[dict[str, str]]:
    configs = []
    for path in sorted((PROJECT_ROOT / "configs").glob("*.yaml")):
        configs.append({"name": path.stem, "path": str(path.relative_to(PROJECT_ROOT))})
    return configs


@app.get("/api/tasks")
def list_tasks() -> list[dict[str, Any]]:
    tasks = load_tasks(PROJECT_ROOT / "data" / "tasks")
    return [
        {
            "id": task.id,
            "title": task.title,
            "difficulty": task.difficulty,
            "tags": task.tags,
            "hidden_cases": len(task.cases),
        }
        for task in tasks
    ]


@app.post("/api/evaluations", status_code=202)
def create_evaluation(request: CreateEvaluationRequest, background_tasks: BackgroundTasks) -> dict[str, Any]:
    cfg = _resolve_config(request)
    run_id = new_run_id(cfg.name)
    run_dir = RUNS_ROOT / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    queued = RunStatus(run_id=run_id, status="queued", progress=0, total=0, message="queued")
    write_status(run_dir, queued)
    RUNS[run_id] = queued
    background_tasks.add_task(_execute, cfg, run_id, request)
    return {
        "run_id": run_id,
        "status": "queued",
        "status_url": f"/api/evaluations/{run_id}",
        "report_url": f"/api/evaluations/{run_id}/report",
    }


@app.get("/api/evaluations")
def list_evaluations(limit: int = 20) -> list[dict[str, Any]]:
    items = []
    for run_dir in list_runs(include_incomplete=True)[: max(1, min(limit, 100))]:
        status_file = run_dir / "status.json"
        status = (
            RunStatus.model_validate_json(status_file.read_text(encoding="utf-8"))
            if status_file.exists()
            else RunStatus(run_id=run_dir.name, status="completed" if (run_dir / "results.json").exists() else "failed")
        )
        config_name = None
        config_file = run_dir / "config.json"
        if config_file.exists():
            try:
                config_name = json.loads(config_file.read_text(encoding="utf-8")).get("name")
            except Exception:
                config_name = None
        items.append(
            {
                "run_id": run_dir.name,
                "config_name": config_name,
                "status": status.status,
                "progress": status.progress,
                "total": status.total,
            }
        )
    return items


@app.get("/api/evaluations/{run_id}")
def get_evaluation(run_id: str) -> dict[str, Any]:
    status = _read_status(run_id)
    payload: dict[str, Any] = {"run_id": run_id, "status": status.model_dump(mode="json")}
    results_file = _run_dir(run_id) / "results.json"
    if results_file.exists():
        run = load_run(run_id)
        payload["config_name"] = run.config_name
        payload["metrics"] = run.metrics.model_dump(mode="json")
        payload["tasks"] = [
            {
                "task_id": task.task_id,
                "passed": task.passed,
                "case_pass_rate": task.case_pass_rate,
                "stop_reason": task.stop_reason,
                "steps": task.steps,
                "tool_calls": len(task.tool_calls),
                "tokens": task.usage.total_tokens,
            }
            for task in run.tasks
        ]
    return payload


@app.get("/api/evaluations/{run_id}/results")
def get_results(run_id: str) -> dict[str, Any]:
    try:
        return load_run(run_id).model_dump(mode="json")
    except FileNotFoundError as exc:
        raise HTTPException(status_code=409, detail=f"run has no results yet: {run_id}") from exc


@app.get("/api/evaluations/{run_id}/report", response_class=PlainTextResponse)
def get_report(run_id: str) -> str:
    report = _run_dir(run_id) / "report.md"
    if not report.exists():
        raise HTTPException(status_code=409, detail=f"report not ready for run: {run_id}")
    return report.read_text(encoding="utf-8")


@app.post("/api/compare", response_class=PlainTextResponse)
def compare(request: CompareRequest) -> str:
    runs = []
    for run_id in request.run_ids:
        try:
            runs.append(load_run(run_id))
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=f"run not found or incomplete: {run_id}") from exc
    return render_comparison(runs)