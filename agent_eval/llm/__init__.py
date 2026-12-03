from agent_eval.llm.base import BaseLLM
from agent_eval.llm.mock import MockLLM

__all__ = ["BaseLLM", "MockLLM", "build_llm"]


def build_llm(cfg, task):
    """Create one model client per task/episode (keeps mock state isolated)."""
    if cfg.llm.provider == "mock":
        return MockLLM(cfg, task)
    if cfg.llm.provider == "deepseek":
        from agent_eval.llm.deepseek import DeepSeekLLM

        return DeepSeekLLM(cfg.llm)
    raise ValueError(f"unknown provider: {cfg.llm.provider}")