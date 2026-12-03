"""System prompt loading + task prompt rendering."""

from __future__ import annotations

import json
from pathlib import Path

from agent_eval.config import EvalConfig
from agent_eval.models import Task


def load_system_prompt(cfg: EvalConfig) -> str:
    path = cfg.path(cfg.agent.prompt_file)
    if not path.exists():
        raise FileNotFoundError(f"prompt file not found: {path}")
    return path.read_text(encoding="utf-8").strip()


def _example_block(task: Task) -> str:
    if not task.examples:
        return "(none)"
    lines = []
    for i, case in enumerate(task.examples, 1):
        args = json.dumps(case.args, ensure_ascii=False)
        kwargs = json.dumps(case.kwargs, ensure_ascii=False)
        expected = json.dumps(case.expected, ensure_ascii=False)
        call = f"args={args}" + (f", kwargs={kwargs}" if case.kwargs else "")
        lines.append(f"{i}. 输入：{call}  ->  期望输出：{expected}")
    return "\n".join(lines)


def build_task_prompt(task: Task, cfg: EvalConfig) -> str:
    """Render the user message.

    Only public examples are shown. Hidden cases stay in the grader process and
    are never serialized into the agent context.
    """
    submit_hint = (
        "通过 `submit_solution` 工具提交最终代码。"
        if "submit_solution" in cfg.tools.enabled
        else "把最终代码放在 ```python 代码块中。"
    )
    return f"""# 编码任务：{task.title}

难度：{task.difficulty}
标签：{", ".join(task.tags) or "无"}

## 题目描述

{task.prompt.strip()}

## 函数签名

```python
def {task.entry_point}({task.signature}):
    ...
```

函数名与参数顺序必须完全一致。题目保证示例中的输入类型合法。

## 公开示例

{_example_block(task)}

## 提交要求

- 只实现 `{task.entry_point}` 函数，不要写 `if __name__ == "__main__"` 测试块。
- 代码自包含，只使用 Python 标准库。
- 不要调用 `input()`，不要读写文件，不要访问网络。
- {submit_hint}
"""