from agent_eval.config import PROJECT_ROOT, load_config
from agent_eval.evaluation.dataset import load_tasks
from agent_eval.tools.doc_search import DocIndex
from agent_eval.tools.registry import ToolRegistry


def _task():
    return next(t for t in load_tasks(PROJECT_ROOT / "data" / "tasks") if t.id == "merge_intervals")


def test_doc_search_returns_relevant_section():
    index = DocIndex(PROJECT_ROOT / "data" / "docs")
    hits = index.search("merge intervals touching", k=3)
    assert hits
    assert any("区间" in hit.title or "merge" in hit.title.lower() for hit in hits)


def test_search_docs_tool():
    cfg = load_config(PROJECT_ROOT / "configs" / "react_mock.yaml")
    registry = ToolRegistry(cfg, _task())
    result = registry.execute("search_docs", {"query": "sliding window"})
    assert result.ok
    assert "patterns.md" in result.content


def test_run_python_tool_reports_traceback():
    cfg = load_config(PROJECT_ROOT / "configs" / "react_mock.yaml")
    registry = ToolRegistry(cfg, _task())
    result = registry.execute("run_python", {"code": "raise ValueError('boom')"})
    assert result.ok  # the tool ran; the *snippet* failed
    assert "ValueError" in result.content


def test_disabled_tool_is_rejected():
    cfg = load_config(PROJECT_ROOT / "configs" / "direct_mock.yaml")
    registry = ToolRegistry(cfg, _task())
    result = registry.execute("run_python", {"code": "print(1)"})
    assert not result.ok
    assert "not enabled" in result.content


def test_submit_solution_requires_code():
    cfg = load_config(PROJECT_ROOT / "configs" / "direct_mock.yaml")
    registry = ToolRegistry(cfg, _task())
    result = registry.execute("submit_solution", {"explanation": "no code"})
    assert not result.ok