import pytest
from pydantic import ValidationError

from agent_eval.config import PROJECT_ROOT, load_config
from agent_eval.evaluation.dataset import load_tasks
from agent_eval.prompts import build_task_prompt


def test_all_configs_load():
    paths = sorted((PROJECT_ROOT / "configs").glob("*.yaml"))
    assert len(paths) >= 5
    for path in paths:
        cfg = load_config(path)
        assert cfg.name


def test_prompt_does_not_leak_hidden_tests_or_reference():
    cfg = load_config(PROJECT_ROOT / "configs" / "react_mock.yaml")
    task = next(t for t in load_tasks(cfg.path(cfg.dataset_dir)) if t.id == "coin_change")
    prompt = build_task_prompt(task, cfg)
    # 6249 only appears in a hidden case, never in the public examples.
    assert "6249" not in prompt
    assert "dp = [0]" not in prompt
    assert "INF = float" not in prompt


def test_unknown_tool_is_rejected(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text(
        "name: bad\ntools:\n  enabled: [definitely_not_a_tool]\n", encoding="utf-8"
    )
    with pytest.raises(ValidationError):
        load_config(path)


def test_missing_submit_tool_is_rejected(tmp_path):
    path = tmp_path / "bad2.yaml"
    path.write_text("name: bad2\ntools:\n  enabled: []\n", encoding="utf-8")
    with pytest.raises(ValueError, match="submit_solution"):
        load_config(path)