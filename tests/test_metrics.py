from agent_eval.config import load_config, PROJECT_ROOT
from agent_eval.evaluation.metrics import compute_metrics
from agent_eval.models import CaseResult, TaskResult, ToolCallRecord, Usage


def _result(task_id, difficulty, passed, cases, tools, usage):
    return TaskResult(
        task_id=task_id,
        title=task_id,
        difficulty=difficulty,
        passed=passed,
        cases=[CaseResult(name=f"c{i}", passed=value) for i, value in enumerate(cases)],
        tool_calls=[
            ToolCallRecord(step=1, name=name, ok=ok, arguments={}) for name, ok in tools
        ],
        usage=Usage(
            prompt_tokens=usage[0],
            completion_tokens=usage[1],
            total_tokens=usage[0] + usage[1],
        ),
        steps=2,
        latency_ms=100,
    )


def test_metrics_aggregate_and_exclude_submit_from_tool_average():
    cfg = load_config(PROJECT_ROOT / "configs" / "react_deepseek.yaml")
    results = [
        _result(
            "a", "easy", True, [True, True], [("run_python", True), ("submit_solution", True)], (100, 50)
        ),
        _result(
            "b", "hard", False, [False], [("submit_solution", True)], (200, 100)
        ),
    ]
    metrics = compute_metrics(results, cfg)
    assert metrics.task_pass_rate == 0.5
    assert metrics.case_pass_rate == round(2 / 3, 4)
    assert metrics.avg_tool_calls == 0.5
    assert metrics.tool_calls_by_name == {"run_python": 1, "submit_solution": 2}
    assert metrics.total_tokens == 450
    assert metrics.by_difficulty["easy"].pass_rate == 1.0
    assert metrics.by_difficulty["hard"].pass_rate == 0.0
    assert metrics.estimated_cost_cny > 0