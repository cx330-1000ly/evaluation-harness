from agent_eval.agent.graph import CodeAgent, extract_python_code
from agent_eval.config import PROJECT_ROOT, load_config
from agent_eval.evaluation.dataset import load_tasks
from agent_eval.llm import build_llm


def _run(config_name: str, task_id: str = "two_sum"):
    cfg = load_config(PROJECT_ROOT / "configs" / f"{config_name}.yaml")
    task = next(t for t in load_tasks(cfg.path(cfg.dataset_dir)) if t.id == task_id)
    return cfg, CodeAgent(cfg, build_llm(cfg, task), task).run()


def test_react_agent_uses_tools_and_submits():
    _, output = _run("react_mock")
    assert output.stop_reason == "submitted"
    assert "def two_sum" in output.code
    names = [call.name for call in output.tool_calls]
    assert names == ["search_docs", "run_python", "submit_solution"]
    assert all(call.ok for call in output.tool_calls)
    assert output.steps == 3
    assert output.usage.total_tokens > 0


def test_direct_agent_has_no_exploration_tools():
    _, output = _run("direct_mock")
    assert output.stop_reason == "submitted"
    assert [call.name for call in output.tool_calls] == ["submit_solution"]


def test_plan_agent_writes_a_plan_before_tools():
    _, output = _run("plan_mock")
    assert output.stop_reason == "submitted"
    assistant_texts = [
        message.get("content", "")
        for message in output.transcript
        if message.get("role") == "assistant"
    ]
    assert any("实现计划" in text for text in assistant_texts)


def test_mock_episode_is_deterministic():
    _, first = _run("react_mock")
    _, second = _run("react_mock")
    assert first.code == second.code
    assert first.usage.total_tokens == second.usage.total_tokens


def test_extract_python_code_prefers_last_fence():
    text = "first\n```python\nx = 1\n```\nsecond\n```py\ndef f():\n    return 2\n```"
    assert extract_python_code(text) == "def f():\n    return 2"
    assert extract_python_code("def f():\n    return 3") == "def f():\n    return 3"
    assert extract_python_code("no code here") is None
def test_submit_on_the_last_allowed_step_is_executed():
    cfg = load_config(PROJECT_ROOT / "configs" / "react_mock.yaml")
    cfg.agent.max_steps = 3  # search -> run -> submit, submit is the final turn
    task = next(t for t in load_tasks(cfg.path(cfg.dataset_dir)) if t.id == "two_sum")
    output = CodeAgent(cfg, build_llm(cfg, task), task).run()
    assert output.stop_reason == "submitted"
    assert "def two_sum" in output.code


def test_task_timeout_stops_before_calling_the_model():
    cfg = load_config(PROJECT_ROOT / "configs" / "react_mock.yaml")
    cfg.task_timeout_s = 0.001
    task = next(t for t in load_tasks(cfg.path(cfg.dataset_dir)) if t.id == "two_sum")
    output = CodeAgent(cfg, build_llm(cfg, task), task).run()
    assert output.stop_reason == "task_timeout"
    assert output.code == ""