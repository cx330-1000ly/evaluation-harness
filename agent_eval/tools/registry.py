"""Tool registry: schema exposure + validated execution.

The registry is the only place that knows how a tool name maps to behavior.
The LangGraph node stays generic: ``execute(name, arguments) -> text``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from agent_eval.config import EvalConfig
from agent_eval.models import Task
from agent_eval.sandbox.executor import format_exec_result, run_python
from agent_eval.tools.doc_search import DocIndex, format_hits
from agent_eval.tools.schemas import SCHEMAS


@dataclass
class ToolExecution:
    ok: bool
    content: str
    duration_ms: float
    error: str | None = None


class ToolRegistry:
    def __init__(self, cfg: EvalConfig, task: Task):
        self.cfg = cfg
        self.task = task
        self._doc_index: DocIndex | None = None

    @property
    def names(self) -> list[str]:
        return list(self.cfg.tools.enabled)

    def schemas(self) -> list[dict[str, Any]]:
        return [SCHEMAS[name] for name in self.names if name in SCHEMAS]

    def _docs(self) -> DocIndex:
        if self._doc_index is None:
            self._doc_index = DocIndex(self.cfg.path(self.cfg.tools.doc_dir))
        return self._doc_index

    def execute(self, name: str, arguments: dict[str, Any]) -> ToolExecution:
        started = time.perf_counter()
        try:
            if name not in self.names:
                raise ValueError(f"tool {name!r} is not enabled for this run")
            if name == "run_python":
                content = self._run_python(arguments)
            elif name == "search_docs":
                content = self._search_docs(arguments)
            elif name == "submit_solution":
                code = arguments.get("code")
                if not isinstance(code, str) or not code.strip():
                    raise ValueError("submit_solution requires non-empty 'code'")
                content = "Solution accepted. Episode finished."
            else:  # pragma: no cover - guarded by config validation
                raise ValueError(f"unknown tool {name!r}")
            return ToolExecution(
                ok=True,
                content=content,
                duration_ms=round((time.perf_counter() - started) * 1000, 2),
            )
        except Exception as exc:  # noqa: BLE001 - surfaced to the model as text
            return ToolExecution(
                ok=False,
                content=f"ERROR: {type(exc).__name__}: {exc}",
                duration_ms=round((time.perf_counter() - started) * 1000, 2),
                error=f"{type(exc).__name__}: {exc}",
            )

    def _run_python(self, arguments: dict[str, Any]) -> str:
        code = arguments.get("code")
        if not isinstance(code, str) or not code.strip():
            raise ValueError("run_python requires non-empty 'code'")
        try:
            requested = float(arguments.get("timeout_s", self.cfg.tools.run_python_timeout_s))
        except (TypeError, ValueError):
            requested = self.cfg.tools.run_python_timeout_s
        timeout = max(0.5, min(requested, 10.0))
        result = run_python(code, timeout_s=timeout, max_output_chars=self.cfg.agent.max_tool_result_chars)
        return format_exec_result(result)

    def _search_docs(self, arguments: dict[str, Any]) -> str:
        query = arguments.get("query")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("search_docs requires non-empty 'query'")
        try:
            k = int(arguments.get("k", self.cfg.tools.doc_top_k))
        except (TypeError, ValueError):
            k = self.cfg.tools.doc_top_k
        k = max(1, min(k, 5))
        return format_hits(self._docs().search(query, k=k))
