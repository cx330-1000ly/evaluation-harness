from agent_eval.config import PROJECT_ROOT
from agent_eval.evaluation.dataset import load_tasks
from agent_eval.sandbox.grader import grade_solution

TASKS = load_tasks(PROJECT_ROOT / "data" / "tasks")


def test_reference_solutions_pass_all_hidden_cases():
    for task in TASKS:
        assert task.reference_solution, f"{task.id} has no reference solution"
        result = grade_solution(task.reference_solution, task)
        assert result.passed, f"{task.id} reference failed: {result.error}"
        assert all(case.passed for case in result.case_results)


def test_wrong_solutions_are_rejected():
    for task in TASKS:
        assert task.wrong_solution, f"{task.id} has no wrong solution"
        result = grade_solution(task.wrong_solution, task)
        assert not result.passed, f"{task.id} wrong solution unexpectedly passed"


def test_missing_entry_point_is_reported():
    task = TASKS[0]
    result = grade_solution("def something_else():\n    return 1\n", task)
    assert not result.passed
    assert result.error and "not found" in result.error


def test_syntax_error_is_reported():
    task = TASKS[0]
    result = grade_solution("def broken(:\n    pass\n", task)
    assert not result.passed
    assert result.error


def test_grading_timeout_is_reported():
    task = TASKS[0]
    result = grade_solution("while True:\n    pass\n", task, timeout_s=1.0)
    assert not result.passed
    assert result.error and "timed out" in result.error
def test_candidate_cannot_read_parent_environment(monkeypatch):
    from agent_eval.models import Task, TestCase

    monkeypatch.setenv("MY_TEST_SECRET", "super-secret")
    task = Task(
        id="env_probe",
        title="environment probe",
        prompt="return the secret env var if visible",
        entry_point="get_secret",
        signature="",
        cases=[TestCase(args=[], expected=None)],
    )
    code = "import os\n\ndef get_secret():\n    return os.environ.get('MY_TEST_SECRET')\n"
    result = grade_solution(code, task)
    assert result.passed, result.error