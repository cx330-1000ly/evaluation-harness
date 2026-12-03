"""Provider-agnostic chat interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from agent_eval.models import LLMResponse


class BaseLLM(ABC):
    """One ``chat`` call = one model turn.

    ``messages`` use the OpenAI chat format (dicts). ``tools`` uses the OpenAI
    function-calling schema. Both DeepSeek and the mock implement this contract,
    so the graph never branches on provider.
    """

    @abstractmethod
    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> LLMResponse:
        raise NotImplementedError