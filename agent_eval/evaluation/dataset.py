"""Dataset loading and validation."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import ValidationError

from agent_eval.models import Task


class DatasetError(RuntimeError):
    pass


def load_tasks(dataset_dir: Path) -> list[Task]:
    if not dataset_dir.exists():
        raise DatasetError(f"dataset directory not found: {dataset_dir}")
    tasks: list[Task] = []
    seen: set[str] = set()
    for path in sorted(dataset_dir.glob("*.yaml")):
        try:
            raw = yaml.safe_load(path.read_text(encoding="utf-8"))
            task = Task.model_validate(raw)
        except (yaml.YAMLError, ValidationError, TypeError) as exc:
            raise DatasetError(f"invalid task file {path.name}: {exc}") from exc
        if task.id in seen:
            raise DatasetError(f"duplicate task id {task.id!r} (file {path.name})")
        seen.add(task.id)
        tasks.append(task)
    if not tasks:
        raise DatasetError(f"no *.yaml tasks found in {dataset_dir}")
    return tasks


def select_tasks(tasks: list[Task], task_ids: list[str] | None = None, limit: int = 0) -> list[Task]:
    if task_ids:
        wanted = set(task_ids)
        unknown = wanted - {t.id for t in tasks}
        if unknown:
            raise DatasetError(f"unknown task ids: {sorted(unknown)}")
        tasks = [t for t in tasks if t.id in wanted]
    if limit and limit > 0:
        tasks = tasks[:limit]
    if not tasks:
        raise DatasetError("task selection is empty")
    return tasks