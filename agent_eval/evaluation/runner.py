"""Experiment orchestration: dataset -> agent episodes -> grading -> artifacts."""

from __future__ import annotations

import json
import os
import re
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Callable

from agent_eval.agent.graph import CodeAgent
from agent_eval.config import EvalConfig, PROJECT_ROOT, resolve_api_key
from agent_eval.evaluation.dataset import load_tasks, select_tasks
from agent_eval.evaluation.metrics import compute_metrics
from agent_eval.evaluation.report import render_report
from agent_eval.llm import build_llm
from agent_eval.models import RunResult, RunStatus, Task, TaskResult, now_iso
from agent_eval.sandbox.grader import grade_solution

ProgressCallback = Callable[[int, int, str, bool], None]


def _slug(text: str, limit: int = 40) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", text).strip("_")
    return (cleaned or "run")[:limit]


def new_run_id(config_name: str) -> str:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{stamp}_{_slug(config_name)}_{uuid.uuid4().hex[:4]}"


def _write_json(path: Path, payload: object) -> None:
    """Atomic-ish JSON write.

    On Windows, ``os.replace`` fails if another thread/process has the target
    open for reading (e.g. the API polls status.json while a task finishes).
    Retry briefly, then fall back to a direct write.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(payload, ensure_ascii=False, indent=2, default=str)
    tmp = path.with_suffix(path.suffix + ".tmp")
    for attempt in range(12):
        try:
            tmp.write_text(data, encoding="utf-8")
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.01 * (attempt + 1))
    path.write_text(data, encoding="utf-8")


def write_status(run_dir: Path, status: RunStatus) -> None:
    _write_json(run_dir / "status.json", status.model_dump(mode="json"))


def run_task(cfg: EvalConfig, task: Task, run_dir: Path) -> TaskResult:
    started = time.perf_counter()
    task_dir = run_dir / "tasks" / task.id
    task_dir.mkdir(parents=True, exist_ok=True)

    try:
        llm = build_llm(cfg, task)
        agent = CodeAgent(cfg, llm, task)
        output = agent.run()
    except Exception as exc:  # noqa: BLE001 - one bad episode must not kill the run
        latency_ms = round((time.perf_counter() - started) * 1000, 2)
        result = TaskResult(
            task_id=task.id,
            title=task.title,
            difficulty=task.difficulty,
            error=f"{type(exc).__name__}: {exc}",
            stop_reason="agent_error",
            latency_ms=latency_ms,
        )
        _write_json(task_dir / "result.json", result.model_dump(mode="json"))
        return result

    grade = grade_solution(output.code, task)
    latency_ms = round((time.perf_counter() - started) * 1000, 2)
    cases_passed = sum(1 for case in grade.case_results if case.passed)
    result = TaskResult(
        task_id=task.id,
        title=task.title,
        difficulty=task.difficulty,
        passed=grade.passed,
        case_pass_rate=round(cases_passed / len(grade.case_results), 4) if grade.case_results else 0.0,
        cases=grade.case_results,
        solution_code=output.code,
        explanation=output.explanation,
        error=grade.error,
        stop_reason=output.stop_reason,
        steps=output.steps,
        tool_calls=output.tool_calls,
        usage=output.usage,
        latency_ms=latency_ms,
        transcript=output.transcript,
    )

    (task_dir / "solution.py").write_text(output.code or "", encoding="utf-8")
    _write_json(task_dir / "transcript.json", output.transcript)
    _write_json(task_dir / "result.json", result.model_dump(mode="json"))
    return result


def run_evaluation(
    cfg: EvalConfig,
    *,
    task_ids: list[str] | None = None,
    limit: int = 0,
    workers: int | None = None,
    output_root: Path | None = None,
    run_id: str | None = None,
    progress: ProgressCallback | None = None,
) -> RunResult:
    """Run one complete experiment and persist all artifacts."""
    if cfg.llm.provider == "deepseek":
        resolve_api_key(cfg.llm)  # fail before creating a run folder

    tasks = select_tasks(load_tasks(cfg.path(cfg.dataset_dir)), task_ids=task_ids, limit=limit)
    total = len(tasks)
    root = output_root or (PROJECT_ROOT / "runs")
    run_id = run_id or new_run_id(cfg.name)
    run_dir = root / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    _write_json(run_dir / "config.json", cfg.snapshot())
    status = RunStatus(run_id=run_id, status="running", progress=0, total=total, message="starting")
    write_status(run_dir, status)

    started_at = now_iso()
    results: dict[int, TaskResult] = {}
    notes: list[str] = []
    worker_count = max(1, workers if workers is not None else cfg.workers)

    try:
        with ThreadPoolExecutor(max_workers=worker_count) as pool:
            futures = {
                pool.submit(run_task, cfg, task, run_dir): (index, task)
                for index, task in enumerate(tasks)
            }
            done = 0
            for future in as_completed(futures):
                index, task = futures[future]
                try:
                    results[index] = future.result()
                except Exception as exc:  # noqa: BLE001
                    results[index] = TaskResult(
                        task_id=task.id,
                        title=task.title,
                        difficulty=task.difficulty,
                        error=f"runner error: {type(exc).__name__}: {exc}",
                        stop_reason="runner_error",
                    )
                done += 1
                status = RunStatus(
                    run_id=run_id,
                    status="running",
                    progress=done,
                    total=total,
                    message=f"{task.id}: {'pass' if results[index].passed else 'fail'}",
                )
                write_status(run_dir, status)
                if progress:
                    progress(done, total, task.id, results[index].passed)
    except Exception as exc:  # noqa: BLE001
        write_status(
            run_dir,
            RunStatus(run_id=run_id, status="failed", progress=0, total=total, message="run failed", error=str(exc)),
        )
        raise

    ordered = [results[i] for i in range(total)]
    metrics = compute_metrics(ordered, cfg)
    if any(r.stop_reason == "agent_error" for r in ordered):
        notes.append("some tasks failed before grading; check error fields and the API key/network")
    if cfg.llm.provider == "mock":
        notes.append("MockLLM run: metrics are simulated and only validate the harness.")

    run = RunResult(
        run_id=run_id,
        config_name=cfg.name,
        started_at=started_at,
        finished_at=now_iso(),
        config_snapshot=cfg.snapshot(),
        metrics=metrics,
        tasks=ordered,
        notes=notes,
        status="completed",
    )
    _write_json(run_dir / "results.json", run.model_dump(mode="json"))
    (run_dir / "report.md").write_text(render_report(run), encoding="utf-8")
    write_status(
        run_dir,
        RunStatus(
            run_id=run_id,
            status="completed",
            progress=total,
            total=total,
            message="completed",
            report_path=str(run_dir / "report.md"),
        ),
    )
    return run


def find_run(identifier: str | Path, output_root: Path | None = None) -> Path:
    root = output_root or (PROJECT_ROOT / "runs")
    path = Path(identifier)
    if path.exists():
        return path
    candidate = root / str(identifier)
    if candidate.exists():
        return candidate
    raise FileNotFoundError(f"run not found: {identifier}")


def load_run(identifier: str | Path, output_root: Path | None = None) -> RunResult:
    run_dir = find_run(identifier, output_root)
    results_file = run_dir / "results.json"
    if not results_file.exists():
        raise FileNotFoundError(f"run has no results.json yet: {run_dir}")
    return RunResult.model_validate_json(results_file.read_text(encoding="utf-8"))


def list_runs(output_root: Path | None = None, include_incomplete: bool = False) -> list[Path]:
    root = output_root or (PROJECT_ROOT / "runs")
    if not root.exists():
        return []

    def eligible(path: Path) -> bool:
        if not path.is_dir():
            return False
        if (path / "results.json").exists():
            return True
        return include_incomplete and (path / "status.json").exists()

    return sorted(
        (path for path in root.iterdir() if eligible(path)),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )