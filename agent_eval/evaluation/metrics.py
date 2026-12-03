"""Aggregate per-task results into comparable metrics."""

from __future__ import annotations

from collections import Counter, defaultdict

from agent_eval.config import EvalConfig
from agent_eval.models import DifficultyMetrics, RunMetrics, TaskResult


def compute_metrics(results: list[TaskResult], cfg: EvalConfig) -> RunMetrics:
    total_tasks = len(results)
    if total_tasks == 0:
        return RunMetrics()

    passed_tasks = sum(1 for r in results if r.passed)
    all_cases = sum(len(r.cases) for r in results)
    passed_cases = sum(sum(1 for c in r.cases if c.passed) for r in results)

    # "Tool calls" in the headline metric excludes submit_solution, otherwise
    # every run gets a free +1 and tool-use differences look smaller.
    productive_calls = [
        call for r in results for call in r.tool_calls if call.name != "submit_solution"
    ]
    all_calls = [call for r in results for call in r.tool_calls]
    by_name = Counter(call.name for call in all_calls)
    failed_calls = sum(1 for call in all_calls if not call.ok)

    prompt_tokens = sum(r.usage.prompt_tokens for r in results)
    completion_tokens = sum(r.usage.completion_tokens for r in results)
    total_tokens = sum(r.usage.total_tokens for r in results)

    by_difficulty: dict[str, DifficultyMetrics] = {}
    grouped: dict[str, list[TaskResult]] = defaultdict(list)
    for result in results:
        grouped[result.difficulty].append(result)
    for difficulty, items in grouped.items():
        passed = sum(1 for item in items if item.passed)
        by_difficulty[difficulty] = DifficultyMetrics(
            tasks=len(items),
            passed=passed,
            pass_rate=round(passed / len(items), 4),
        )

    cost = (
        prompt_tokens / 1_000_000 * cfg.llm.input_price_per_1m
        + completion_tokens / 1_000_000 * cfg.llm.output_price_per_1m
    )

    return RunMetrics(
        task_count=total_tasks,
        passed_tasks=passed_tasks,
        task_pass_rate=round(passed_tasks / total_tasks, 4),
        case_pass_rate=round(passed_cases / all_cases, 4) if all_cases else 0.0,
        avg_steps=round(sum(r.steps for r in results) / total_tasks, 2),
        avg_tool_calls=round(len(productive_calls) / total_tasks, 2),
        tool_calls_by_name=dict(sorted(by_name.items())),
        tool_error_rate=round(failed_calls / len(all_calls), 4) if all_calls else 0.0,
        step_limit_tasks=sum(1 for r in results if r.stop_reason == "step_limit"),
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        avg_tokens_per_task=round(total_tokens / total_tasks, 1),
        avg_latency_ms=round(sum(r.latency_ms for r in results) / total_tasks, 1),
        estimated_cost_cny=round(cost, 4),
        by_difficulty=by_difficulty,
    )