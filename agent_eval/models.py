"""Pydantic models shared by the dataset, agent, runner, and API layers.

Keeping every boundary typed has two benefits:
1. A malformed task file or config fails *before* an expensive evaluation starts.
2. Run results are self-describing, so reports/comparisons can be regenerated later.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

Difficulty = Literal["easy", "medium", "hard"]
Strategy = Literal["direct", "react", "plan"]
Provider = Literal["mock", "deepseek"]


def now_iso() -> str:
    """Local timezone, ISO-8601, second precision (user-facing timestamps)."""
    return datetime.now().astimezone().isoformat(timespec="seconds")


class TestCase(BaseModel):
    """One hidden (or public) test case.

    ``args`` / ``kwargs`` are passed positionally / by keyword to the
    candidate function. ``expected`` must be JSON-serializable so the same case
    can be shipped to an isolated grader process.
    """

    model_config = ConfigDict(extra="forbid")

    name: str | None = None
    args: list[Any] = Field(default_factory=list)
    kwargs: dict[str, Any] = Field(default_factory=dict)
    expected: Any


class Task(BaseModel):
    """A single coding problem.

    ``reference_solution`` and ``wrong_solution`` are only used by the mock
    model to make offline demos meaningful. They are never inserted into the
    prompt sent to a real model.
    """

    model_config = ConfigDict(extra="forbid")

    id: str
    title: str
    prompt: str
    entry_point: str
    signature: str
    difficulty: Difficulty = "medium"
    tags: list[str] = Field(default_factory=list)
    time_limit_s: float = 5.0
    examples: list[TestCase] = Field(default_factory=list)
    cases: list[TestCase] = Field(min_length=1)
    reference_solution: str | None = None
    wrong_solution: str | None = None

    @field_validator("id")
    @classmethod
    def _clean_id(cls, value: str) -> str:
        value = value.strip()
        if not value or not all(ch.isalnum() or ch in "_-" for ch in value):
            raise ValueError("task id may only contain letters, digits, '_' and '-'")
        return value


class Usage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    def add(self, other: "Usage") -> "Usage":
        return Usage(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
            total_tokens=self.total_tokens + other.total_tokens,
        )


class ToolCall(BaseModel):
    """A normalized tool call, independent of provider SDK types."""

    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    raw_arguments: str = ""


class LLMResponse(BaseModel):
    content: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    usage: Usage = Field(default_factory=Usage)
    finish_reason: str | None = None


class ToolCallRecord(BaseModel):
    step: int
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    ok: bool = True
    duration_ms: float = 0.0
    result_preview: str = ""
    error: str | None = None


class CaseResult(BaseModel):
    name: str
    passed: bool
    duration_ms: float = 0.0
    error: str | None = None
    actual_repr: str | None = None


class GradeResult(BaseModel):
    passed: bool
    case_results: list[CaseResult]
    error: str | None = None
    duration_ms: float = 0.0


class TaskResult(BaseModel):
    task_id: str
    title: str
    difficulty: Difficulty
    passed: bool = False
    case_pass_rate: float = 0.0
    cases: list[CaseResult] = Field(default_factory=list)
    solution_code: str = ""
    explanation: str = ""
    error: str | None = None
    stop_reason: str = "unknown"
    steps: int = 0
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    usage: Usage = Field(default_factory=Usage)
    latency_ms: float = 0.0
    transcript: list[dict[str, Any]] = Field(default_factory=list)


class DifficultyMetrics(BaseModel):
    tasks: int = 0
    passed: int = 0
    pass_rate: float = 0.0


class RunMetrics(BaseModel):
    task_count: int = 0
    passed_tasks: int = 0
    task_pass_rate: float = 0.0
    case_pass_rate: float = 0.0
    avg_steps: float = 0.0
    avg_tool_calls: float = 0.0
    tool_calls_by_name: dict[str, int] = Field(default_factory=dict)
    tool_error_rate: float = 0.0
    step_limit_tasks: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    avg_tokens_per_task: float = 0.0
    avg_latency_ms: float = 0.0
    estimated_cost_cny: float = 0.0
    by_difficulty: dict[str, DifficultyMetrics] = Field(default_factory=dict)


class RunResult(BaseModel):
    run_id: str
    config_name: str
    started_at: str = Field(default_factory=now_iso)
    finished_at: str | None = None
    config_snapshot: dict[str, Any] = Field(default_factory=dict)
    metrics: RunMetrics = Field(default_factory=RunMetrics)
    tasks: list[TaskResult] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    status: Literal["running", "completed", "failed"] = "completed"


class RunStatus(BaseModel):
    run_id: str
    status: Literal["queued", "running", "completed", "failed"] = "queued"
    progress: int = 0
    total: int = 0
    message: str = ""
    error: str | None = None
    report_path: str | None = None