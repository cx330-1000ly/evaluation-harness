"""LangGraph implementation of the code agent.

Graph (react / direct)::

    START -> agent -> (tool_calls? -> tools -> agent : END)

Graph (plan)::

    START -> plan -> agent -> (tool_calls? -> tools -> agent : END)

The graph owns *control flow only*. Prompting, tool execution and grading live
in separate modules, which makes each piece testable and replaceable.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from agent_eval.config import EvalConfig
from agent_eval.llm.base import BaseLLM
from agent_eval.models import LLMResponse, Task, ToolCallRecord, Usage
from agent_eval.prompts import build_task_prompt, load_system_prompt
from agent_eval.tools.registry import ToolRegistry

_FENCE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


class AgentState(TypedDict, total=False):
    messages: list[dict[str, Any]]
    step: int
    tool_records: list[ToolCallRecord]
    usage: Usage
    submitted_code: str | None
    explanation: str
    stop_reason: str
    finished: bool
    planned: bool


@dataclass
class AgentOutput:
    code: str
    explanation: str
    stop_reason: str
    steps: int
    tool_calls: list[ToolCallRecord]
    usage: Usage
    transcript: list[dict[str, Any]] = field(default_factory=list)


def extract_python_code(text: str | None) -> str | None:
    """Prefer the last fenced block; fall back to a raw ``def`` body."""
    if not text:
        return None
    blocks = _FENCE.findall(text)
    if blocks:
        return blocks[-1].strip()
    stripped = text.strip()
    if stripped.startswith(("def ", "class ", "from ", "import ")):
        return stripped
    return None


class CodeAgent:
    def __init__(self, cfg: EvalConfig, llm: BaseLLM, task: Task):
        self.cfg = cfg
        self.llm = llm
        self.task = task
        self.registry = ToolRegistry(cfg, task)
        self.tools = self.registry.schemas()
        self.max_steps = cfg.agent.max_steps
        self._deadline: float | None = None
        self.graph = self._build_graph()

    # ----------------------------------------------------------------- graph
    def _build_graph(self):
        builder = StateGraph(AgentState)
        builder.add_node("agent", self._agent_node)
        builder.add_node("tools", self._tools_node)

        if self.cfg.agent.strategy == "plan":
            builder.add_node("plan", self._plan_node)
            builder.add_edge(START, "plan")
            builder.add_edge("plan", "agent")
        else:
            builder.add_edge(START, "agent")

        builder.add_conditional_edges(
            "agent", self._route_after_agent, {"tools": "tools", "end": END}
        )
        builder.add_conditional_edges(
            "tools", self._route_after_tools, {"agent": "agent", "end": END}
        )
        return builder.compile()

    # ------------------------------------------------------------------ nodes
    def _plan_node(self, state: AgentState) -> AgentState:
        if state.get("planned"):
            return state
        request = {
            "role": "user",
            "content": (
                "在写代码之前，请先制定实现计划：列出输入输出、边界条件、"
                "算法选择与验证步骤。暂时不要提交代码。"
            ),
        }
        messages = state["messages"] + [request]
        response = self.llm.chat(messages, tools=None)
        state["usage"] = state.get("usage", Usage()).add(response.usage)
        state["messages"] = messages + [
            {"role": "assistant", "content": response.content or ""},
            {
                "role": "user",
                "content": "计划已收到。现在按计划实现，并用工具验证后提交。",
            },
        ]
        state["planned"] = True
        state["step"] = state.get("step", 0)
        # Planner latency is included in the task latency by the runner; we do
        # not count it as an agent step because it consumes no tool calls.
        return state

    def _agent_node(self, state: AgentState) -> AgentState:
        if self._deadline is not None and time.monotonic() > self._deadline:
            state["stop_reason"] = "task_timeout"
            state["finished"] = True
            return state

        state["step"] = state.get("step", 0) + 1
        response: LLMResponse = self.llm.chat(state["messages"], tools=self.tools or None)
        state["usage"] = state.get("usage", Usage()).add(response.usage)
        state["messages"] = state["messages"] + [self._assistant_message(response)]

        if not response.tool_calls:
            state["stop_reason"] = "final_answer"
            state["finished"] = True
        # If tool calls exist, always execute them. The tools node stops the
        # episode after the final allowed step, so a submit on the last step works.
        return state

    def _tools_node(self, state: AgentState) -> AgentState:
        messages = state["messages"]
        records = state.get("tool_records", [])
        step = state.get("step", 0)

        for tool_call in self._last_tool_calls(messages):
            function = tool_call["function"]
            name = function["name"]
            arguments = function["arguments"]
            execution = self.registry.execute(name, arguments)
            content = execution.content[: self.cfg.agent.max_tool_result_chars]
            messages.append(
                {"role": "tool", "tool_call_id": tool_call["id"], "content": content}
            )
            records.append(
                ToolCallRecord(
                    step=step,
                    name=name,
                    arguments=arguments,
                    ok=execution.ok,
                    duration_ms=execution.duration_ms,
                    result_preview=content[:600],
                    error=execution.error,
                )
            )
            if name == "submit_solution" and execution.ok:
                state["submitted_code"] = arguments.get("code", "")
                state["explanation"] = arguments.get("explanation", "")
                state["stop_reason"] = "submitted"
                state["finished"] = True

        state["messages"] = messages
        state["tool_records"] = records
        if not state.get("finished") and step >= self.max_steps:
            # Tool budget exhausted: return whatever the model has produced.
            state["stop_reason"] = "step_limit"
            state["finished"] = True
        return state

    # ----------------------------------------------------------------- routes
    def _route_after_agent(self, state: AgentState) -> str:
        if state.get("finished"):
            return "end"
        if state.get("messages") and self._last_tool_calls(state["messages"]):
            return "tools"
        return "end"

    def _route_after_tools(self, state: AgentState) -> str:
        if state.get("finished") or state.get("step", 0) >= self.max_steps:
            return "end"
        return "agent"

    # ---------------------------------------------------------------- helpers
    @staticmethod
    def _assistant_message(response: LLMResponse) -> dict[str, Any]:
        message: dict[str, Any] = {
            "role": "assistant",
            "content": response.content or "",
        }
        if response.tool_calls:
            message["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": tc.raw_arguments or json.dumps(tc.arguments, ensure_ascii=False),
                    },
                }
                for tc in response.tool_calls
            ]
        return message

    @staticmethod
    def _last_tool_calls(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        for message in reversed(messages):
            if message.get("role") == "assistant":
                calls = []
                for raw in message.get("tool_calls") or []:
                    function = raw.get("function") or {}
                    try:
                        arguments = json.loads(function.get("arguments") or "{}")
                        if not isinstance(arguments, dict):
                            arguments = {}
                    except json.JSONDecodeError:
                        arguments = {}
                    calls.append(
                        {
                            "id": raw.get("id", "missing_id"),
                            "function": {"name": function.get("name", ""), "arguments": arguments},
                        }
                    )
                return calls
            if message.get("role") == "tool":
                continue
            break
        return []

    # -------------------------------------------------------------------- run
    def run(self) -> AgentOutput:
        system_prompt = load_system_prompt(self.cfg)
        task_prompt = build_task_prompt(self.task, self.cfg)
        initial: AgentState = {
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": task_prompt},
            ],
            "step": 0,
            "tool_records": [],
            "usage": Usage(),
            "submitted_code": None,
            "explanation": "",
            "stop_reason": "unknown",
            "finished": False,
            "planned": False,
        }
        self._deadline = time.monotonic() + self.cfg.task_timeout_s
        final_state = self.graph.invoke(
            initial,
            config={"recursion_limit": max(25, 4 * self.max_steps + 10)},
        )

        code = final_state.get("submitted_code")
        if not code:
            # Fallback for models that ignore the submit tool and answer inline.
            for message in reversed(final_state["messages"]):
                if message.get("role") == "assistant":
                    code = extract_python_code(message.get("content"))
                    if code:
                        break
        stop_reason = final_state.get("stop_reason", "unknown")
        if not code and stop_reason != "task_timeout":
            stop_reason = "no_solution"

        return AgentOutput(
            code=code or "",
            explanation=final_state.get("explanation", ""),
            stop_reason=stop_reason,
            steps=final_state.get("step", 0),
            tool_calls=final_state.get("tool_records", []),
            usage=final_state.get("usage", Usage()),
            transcript=final_state.get("messages", []),
        )