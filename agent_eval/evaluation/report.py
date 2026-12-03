"""Markdown reports: one run, and multi-run comparison."""

from __future__ import annotations

from agent_eval.models import RunResult

_DIFFICULTY_ORDER = ("easy", "medium", "hard")
_DIFFICULTY_CN = {"easy": "简单", "medium": "中等", "hard": "困难"}


def _cell(value: object, limit: int = 60) -> str:
    text = str(value if value is not None else "").replace("\n", " ").replace("|", "\\|")
    if len(text) > limit:
        text = text[: limit - 1] + "…"
    return text


def _pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def render_report(run: RunResult) -> str:
    cfg = run.config_snapshot
    llm = cfg.get("llm", {})
    agent = cfg.get("agent", {})
    tools = cfg.get("tools", {})
    metrics = run.metrics

    lines: list[str] = []
    lines.append(f"# 评测报告：{run.config_name}")
    lines.append("")
    lines.append(f"- run_id：`{run.run_id}`")
    lines.append(f"- 开始时间：{run.started_at}")
    lines.append(f"- 结束时间：{run.finished_at or '-'}")
    lines.append(f"- 模型：`{llm.get('provider')}` / `{llm.get('model')}`")
    lines.append(f"- 策略：`{agent.get('strategy')}`，最大步数 {agent.get('max_steps')}，temperature {llm.get('temperature')}")
    lines.append(f"- 工具：{', '.join(f'`{t}`' for t in tools.get('enabled', []))}")
    lines.append(f"- 提示词：`{agent.get('prompt_file')}`")
    if llm.get("provider") == "mock":
        lines.append("")
        lines.append("> **注意**：本次使用 MockLLM 模拟器，指标仅用于验证评测链路，不代表真实模型能力。")
    lines.append("")

    lines.append("## 核心指标")
    lines.append("")
    lines.append("| 指标 | 数值 |")
    lines.append("| --- | --- |")
    lines.append(f"| 任务通过率 | **{_pct(metrics.task_pass_rate)}** ({metrics.passed_tasks}/{metrics.task_count}) |")
    lines.append(f"| 用例通过率 | {_pct(metrics.case_pass_rate)} |")
    lines.append(f"| 平均步数 | {metrics.avg_steps} |")
    lines.append(f"| 平均工具调用（不含提交） | {metrics.avg_tool_calls} |")
    lines.append(f"| 工具错误率 | {_pct(metrics.tool_error_rate)} |")
    lines.append(f"| 触发步数上限的任务 | {metrics.step_limit_tasks} |")
    lines.append(f"| Token 总量（输入/输出） | {metrics.total_tokens} ({metrics.prompt_tokens}/{metrics.completion_tokens}) |")
    lines.append(f"| 平均 Token/任务 | {metrics.avg_tokens_per_task} |")
    lines.append(f"| 平均耗时/任务 | {metrics.avg_latency_ms} ms |")
    lines.append(f"| 预估费用 | ¥{metrics.estimated_cost_cny:.4f} |")
    lines.append("")

    lines.append("## 分难度表现")
    lines.append("")
    lines.append("| 难度 | 通过/总数 | 通过率 |")
    lines.append("| --- | --- | --- |")
    for difficulty in _DIFFICULTY_ORDER:
        item = metrics.by_difficulty.get(difficulty)
        if item:
            lines.append(
                f"| {_DIFFICULTY_CN[difficulty]} | {item.passed}/{item.tasks} | {_pct(item.pass_rate)} |"
            )
    lines.append("")

    lines.append("## 工具使用")
    lines.append("")
    if metrics.tool_calls_by_name:
        lines.append("| 工具 | 调用次数 |")
        lines.append("| --- | --- |")
        for name, count in metrics.tool_calls_by_name.items():
            lines.append(f"| `{name}` | {count} |")
    else:
        lines.append("无工具调用。")
    lines.append("")

    lines.append("## 逐题结果")
    lines.append("")
    lines.append("| 任务 | 难度 | 结果 | 用例 | 步数 | 工具调用 | Tokens | 耗时(ms) | 停止原因 |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for result in run.tasks:
        cases_passed = sum(1 for c in result.cases if c.passed)
        calls = sum(1 for c in result.tool_calls if c.name != "submit_solution")
        status = "✅" if result.passed else "❌"
        lines.append(
            f"| {_cell(result.task_id, 30)} | {_DIFFICULTY_CN.get(result.difficulty, result.difficulty)} | {status} "
            f"| {cases_passed}/{len(result.cases)} | {result.steps} | {calls} | {result.usage.total_tokens} "
            f"| {result.latency_ms:.0f} | `{result.stop_reason}` |"
        )
    lines.append("")

    failed = [r for r in run.tasks if not r.passed]
    if failed:
        lines.append("## 失败分析")
        lines.append("")
        for result in failed:
            lines.append(f"### {result.task_id}")
            lines.append("")
            if result.error:
                lines.append(f"- 错误：`{_cell(result.error, 300)}`")
            failing = [c for c in result.cases if not c.passed][:3]
            for case in failing:
                detail = case.error or "output mismatch"
                actual = f"；实际输出 `{_cell(case.actual_repr, 80)}`" if case.actual_repr else ""
                lines.append(f"- 用例 `{case.name}`：{_cell(detail, 200)}{actual}")
            if not result.solution_code:
                lines.append("- 未产出可评分的代码。")
            lines.append("")

    lines.append("## 复现命令")
    lines.append("")
    lines.append("```bash")
    lines.append(f"python -m agent_eval.cli run -c configs/{run.config_name}.yaml")
    lines.append("```")
    lines.append("")
    lines.append("> 费用按配置中的 token 单价估算，仅作参考；实际账单以服务商为准。")
    return "\n".join(lines)


def render_comparison(runs: list[RunResult]) -> str:
    lines: list[str] = []
    lines.append("# Agent 配置对比")
    lines.append("")
    lines.append("| 配置 | 模型 | 策略 | 任务通过率 | 用例通过率 | 简单 | 中等 | 困难 | 平均工具调用 | 平均步数 | Tokens/任务 | 平均耗时(ms) | 预估费用(¥) |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for run in runs:
        m = run.metrics
        llm = run.config_snapshot.get("llm", {})
        strategy = run.config_snapshot.get("agent", {}).get("strategy", "-")
        cells = []
        for difficulty in _DIFFICULTY_ORDER:
            item = m.by_difficulty.get(difficulty)
            cells.append(_pct(item.pass_rate) if item else "-")
        lines.append(
            f"| {_cell(run.config_name, 28)} | `{llm.get('model')}` | {strategy} "
            f"| **{_pct(m.task_pass_rate)}** ({m.passed_tasks}/{m.task_count}) | {_pct(m.case_pass_rate)} "
            f"| {cells[0]} | {cells[1]} | {cells[2]} | {m.avg_tool_calls} | {m.avg_steps} "
            f"| {m.avg_tokens_per_task} | {m.avg_latency_ms} | {m.estimated_cost_cny:.4f} |"
        )
    lines.append("")
    lines.append("## 解读提示")
    lines.append("")
    lines.append("- 只有保持数据集、模型、temperature 等条件一致，才能把差异归因于提示词或工具组合。")
    lines.append("- 样本量较小时（如 10 题），1 题差异就是 10 个百分点，应结合用例通过率与失败原因判断。")
    lines.append("- 若使用 MockLLM，以上数字是模拟结果，不可当作真实模型结论。")
    lines.append("")
    lines.append("## 运行记录")
    lines.append("")
    for run in runs:
        lines.append(f"- `{run.run_id}` — {run.config_name} — {run.started_at}")
    return "\n".join(lines)