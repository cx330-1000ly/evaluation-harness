"""Experiment configuration: YAML on disk -> validated Pydantic object."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, field_validator

PROJECT_ROOT = Path(__file__).resolve().parents[1]

KNOWN_TOOLS = {"search_docs", "run_python", "submit_solution"}


class LLMConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider: Literal["mock", "deepseek"] = "mock"
    model: str = "deepseek-chat"
    base_url: str = "https://api.deepseek.com"
    api_key_env: str = "DEEPSEEK_API_KEY"
    temperature: float = 0.0
    max_tokens: int = 2048
    timeout_s: float = 60.0
    max_retries: int = 2

    # Offline mock knobs (ignored by the real provider).
    mock_solve_rate: float = 0.9
    mock_seed: int = 7

    # RMB per 1M tokens; used only for a rough cost estimate in reports.
    input_price_per_1m: float = 2.0
    output_price_per_1m: float = 8.0

    @field_validator("mock_solve_rate")
    @classmethod
    def _rate_in_range(cls, value: float) -> float:
        if not 0.0 <= value <= 1.0:
            raise ValueError("mock_solve_rate must be between 0 and 1")
        return value


class AgentConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    strategy: Literal["direct", "react", "plan"] = "react"
    max_steps: int = 6
    prompt_file: str = "data/prompts/system_react.md"
    max_tool_result_chars: int = 4000

    @field_validator("max_steps")
    @classmethod
    def _steps_positive(cls, value: int) -> int:
        if value < 1:
            raise ValueError("max_steps must be >= 1")
        return value


class ToolsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: list[str] = Field(default_factory=lambda: ["search_docs", "run_python", "submit_solution"])
    doc_dir: str = "data/docs"
    run_python_timeout_s: float = 5.0
    doc_top_k: int = 3

    @field_validator("enabled")
    @classmethod
    def _known_tools(cls, value: list[str]) -> list[str]:
        unknown = set(value) - KNOWN_TOOLS
        if unknown:
            raise ValueError(f"unknown tools: {sorted(unknown)}; known tools: {sorted(KNOWN_TOOLS)}")
        return value


class EvalConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    dataset_dir: str = "data/tasks"
    task_timeout_s: float = 120.0
    workers: int = 1
    llm: LLMConfig = Field(default_factory=LLMConfig)
    agent: AgentConfig = Field(default_factory=AgentConfig)
    tools: ToolsConfig = Field(default_factory=ToolsConfig)

    source_path: Path | None = Field(default=None, exclude=True)

    def path(self, relative: str | Path) -> Path:
        """Resolve a config path relative to the repository root."""
        path = Path(relative)
        return path if path.is_absolute() else (PROJECT_ROOT / path)

    def snapshot(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


def load_config(path: str | Path) -> EvalConfig:
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    config_path = Path(path)
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path
    if not config_path.exists():
        raise FileNotFoundError(f"config not found: {config_path}")

    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    cfg = EvalConfig.model_validate(raw)
    cfg.source_path = config_path
    if cfg.llm.provider == "deepseek" and os.environ.get("DEEPSEEK_BASE_URL"):
        cfg.llm.base_url = os.environ["DEEPSEEK_BASE_URL"].strip()

    # Fail fast on broken references instead of failing once per task.
    prompt_path = cfg.path(cfg.agent.prompt_file)
    if not prompt_path.exists():
        raise FileNotFoundError(f"prompt file not found: {prompt_path}")
    doc_dir = cfg.path(cfg.tools.doc_dir)
    if "search_docs" in cfg.tools.enabled and not doc_dir.exists():
        raise FileNotFoundError(f"document directory not found: {doc_dir}")

    if "submit_solution" not in cfg.tools.enabled:
        raise ValueError(
            "submit_solution must be enabled: it is the canonical way for an agent to return code"
        )
    return cfg


def resolve_api_key(cfg: LLMConfig) -> str:
    key = os.environ.get(cfg.api_key_env, "").strip()
    if not key:
        raise RuntimeError(
            f"missing API key: set {cfg.api_key_env} in the environment or in .env "
            f"(see .env.example)"
        )
    return key