"""Deterministic offline model used to demo/test the full pipeline.

IMPORTANT: this is a *simulator*, not a real model. It reads the task's
reference solution (which is never placed in the prompt) and deliberately
fails a fraction of tasks according to ``mock_solve_rate``. Its metrics are
therefore synthetic and must not be reported as real agent performance.

What it *does* validate is everything around the model:
tool-call plumbing, prompt/state handling, graph routing, sandbox execution,
grading, token accounting and report generation.
"""

from __future__ import annotations

import json
import random
from typing import Any

from agent_eval.config import EvalConfig
from agent_eval.llm.base import BaseLLM
from agent_eval.models import LLMResponse, Task, ToolCall, Usage


def _estimate_tokens(value: Any) -> int:
    text = json.dumps(value, ensure_ascii=False, default=str)
    # Rough mixed Chinese/English estimate; only used by the mock.
    return max(1, len(text) // 3)


def _param_names(signature: str) -> list[str]:
    names: list[str] = []
    depth = 0
    current = ""
    for ch in signature:
        if ch in "[({":
            depth += 1
        elif ch in "])}":
            depth -= 1
        if ch == "," and depth == 0:
            names.append(current)
            current = ""
        else:
            current += ch
    if current.strip():
        names.append(current)
    cleaned = []
    for part in names:
        name = part.split(":")[0].split("=")[0].strip().lstrip("*")
        if name:
            cleaned.append(name)
    return cleaned


class MockLLM(BaseLLM):
    def __init__(self, cfg: EvalConfig, task: Task):
        self.cfg = cfg
        self.task = task
        self._call_no = 0
        rng = random.Random(f"{cfg.llm.mock_seed}:{task.id}")  # strategy-independent: higher solve_rate => superset of passes
        rate = cfg.llm.mock_solve_rate
        if cfg.agent.strategy == "plan":
            rate = min(1.0, rate + 0.05)
        self.should_solve = rng.random() < rate

    # ------------------------------------------------------------------ code
    def _final_code(self) -> str:
        if self.should_solve and self.task.reference_solution:
            return self.task.reference_solution.strip()
        if self.task.wrong_solution:
            return self.task.wrong_solution.strip()
        params = ", ".join(_param_names(self.task.signature))
        return f"def {self.task.entry_point}({params}):\n    return None\n"

    def _smoke_test(self) -> str:
        code = self._final_code()
        example = self.task.examples[0] if self.task.examples else None
        if example is None:
            return code + "\n\nprint('loaded')\n"
        args = repr(example.args)
        expected = repr(example.expected)
        return (
            f"{code}\n\n"
            f"result = {self.task.entry_point}(*{args})\n"
            f"print('result:', result)\n"
            f"assert result == {expected}, f'expected {expected}, got {{result}}'\n"
            f"print('OK')\n"
        )

    def _plan(self) -> str:
        return (
            "实现计划：\n"
            f"1. 重新确认 `{self.task.entry_point}` 的输入输出与边界条件。\n"
            "2. 选择合适的数据结构与算法，先写出最直接的版本。\n"
            "3. 用公开示例验证基本正确性，再补一个空输入/重复元素之类的边界用例。\n"
            "4. 检查复杂度和函数签名，确认无误后提交。"
        )

    def _tool_call(self, name: str, arguments: dict[str, Any]) -> LLMResponse:
        self._call_no += 1
        call = ToolCall(
            id=f"mock_call_{self._call_no}",
            name=name,
            arguments=arguments,
            raw_arguments=json.dumps(arguments, ensure_ascii=False),
        )
        completion = _estimate_tokens(arguments)
        return LLMResponse(
            content=None,
            tool_calls=[call],
            usage=Usage(prompt_tokens=0, completion_tokens=completion, total_tokens=completion),
            finish_reason="tool_calls",
        )

    def _text(self, content: str) -> LLMResponse:
        completion = _estimate_tokens(content)
        return LLMResponse(
            content=content,
            usage=Usage(prompt_tokens=0, completion_tokens=completion, total_tokens=completion),
            finish_reason="stop",
        )

    # ------------------------------------------------------------------ chat
    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> LLMResponse:
        prompt_tokens = _estimate_tokens(messages)
        names = {t["function"]["name"] for t in (tools or [])}
        last_user = ""
        for message in reversed(messages):
            if message.get("role") == "user":
                last_user = str(message.get("content") or "")
                break

        if "制定实现计划" in last_user:
            response = self._text(self._plan())
        elif "submit_solution" not in names:
            response = self._text("```python\n" + self._final_code() + "\n```")
        else:
            used = set()
            for message in messages:
                if message.get("role") == "assistant":
                    for tc in message.get("tool_calls") or []:
                        used.add((tc.get("function") or {}).get("name"))

            if "search_docs" in names and "search_docs" not in used:
                query = " ".join(self.task.tags) + " " + self.task.title
                response = self._tool_call("search_docs", {"query": query.strip(), "k": 2})
            elif "run_python" in names and "run_python" not in used:
                response = self._tool_call("run_python", {"code": self._smoke_test(), "timeout_s": 5})
            else:
                response = self._tool_call(
                    "submit_solution",
                    {
                        "code": self._final_code(),
                        "explanation": (
                            "按题目要求实现；已用公开示例验证。"
                            if self.should_solve
                            else "实现遇到困难，提交当前版本。"
                        ),
                    },
                )

        response.usage = Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=response.usage.completion_tokens,
            total_tokens=prompt_tokens + response.usage.completion_tokens,
        )
        return response