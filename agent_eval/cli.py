"""Command-line interface.

    python -m agent_eval.cli demo
    python -m agent_eval.cli run -c configs/react_mock.yaml
    python -m agent_eval.cli compare <run_id> <run_id>
    python -m agent_eval.cli doctor
    python -m agent_eval.cli serve --port 8000
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

from rich.console import Console
from rich.table import Table

from agent_eval.config import PROJECT_ROOT, load_config
from agent_eval.evaluation.dataset import load_tasks
from agent_eval.evaluation.report import render_comparison
from agent_eval.evaluation.runner import load_run, run_evaluation
from agent_eval.sandbox.executor import run_python
from agent_eval.sandbox.grader import grade_solution

# Windows consoles often default to GBK; force UTF-8 when the stream allows it
# so Chinese labels and check marks render consistently.
for _stream in (sys.stdout, sys.stderr):
    try:
        if "utf" not in (_stream.encoding or "").lower():
            _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

console = Console()
DEMO_CONFIGS = ["direct_mock", "react_mock", "plan_mock"]

def _print_run_summary(run) -> None:
    m = run.metrics
    table = Table(title=f"Run {run.run_id}", show_header=False)
    table.add_column("指标", style="bold")
    table.add_column("数值")
    table.add_row("任务通过率", f"{m.task_pass_rate * 100:.1f}% ({m.passed_tasks}/{m.task_count})")
    table.add_row("用例通过率", f"{m.case_pass_rate * 100:.1f}%")
    table.add_row("平均步数 / 工具调用", f"{m.avg_steps} / {m.avg_tool_calls}")
    table.add_row("Tokens（输入/输出）", f"{m.total_tokens} ({m.prompt_tokens}/{m.completion_tokens})")
    table.add_row("平均耗时", f"{m.avg_latency_ms:.0f} ms")
    table.add_row("预估费用", f"¥{m.estimated_cost_cny:.4f}")
    console.print(table)
    console.print(f"报告: [green]{PROJECT_ROOT / 'runs' / run.run_id / 'report.md'}[/green]")
    console.print(f"逐题产物: [green]{PROJECT_ROOT / 'runs' / run.run_id / 'tasks'}[/green]")


def _run_progress(done: int, total: int, task_id: str, passed: bool) -> None:
    mark = "[green]PASS[/green]" if passed else "[red]FAIL[/red]"
    console.print(f"  [{done}/{total}] {task_id:<28} {mark}")


def cmd_run(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    console.print(f"[bold]实验:[/bold] {cfg.name}  model={cfg.llm.model}  strategy={cfg.agent.strategy}")
    try:
        run = run_evaluation(
            cfg,
            task_ids=args.task,
            limit=args.limit,
            workers=args.workers,
            progress=None if args.quiet else _run_progress,
        )
    except Exception as exc:  # noqa: BLE001 - user-facing setup errors
        console.print(f"[bold red]实验启动失败:[/bold red] {type(exc).__name__}: {exc}")
        return 1
    _print_run_summary(run)
    return 0


def _print_comparison(runs) -> None:
    table = Table(title="Agent 配置对比")
    table.add_column("配置")
    table.add_column("通过率", justify="right")
    table.add_column("用例", justify="right")
    table.add_column("简单", justify="right")
    table.add_column("中等", justify="right")
    table.add_column("困难", justify="right")
    table.add_column("工具/题", justify="right")
    table.add_column("Tokens/题", justify="right")
    table.add_column("耗时/题", justify="right")
    for run in runs:
        m = run.metrics
        def pct(d):
            item = m.by_difficulty.get(d)
            return f"{item.pass_rate * 100:.0f}%" if item else "-"
        table.add_row(
            run.config_name,
            f"{m.task_pass_rate * 100:.0f}% ({m.passed_tasks}/{m.task_count})",
            f"{m.case_pass_rate * 100:.0f}%",
            pct("easy"),
            pct("medium"),
            pct("hard"),
            f"{m.avg_tool_calls:.1f}",
            f"{m.avg_tokens_per_task:.0f}",
            f"{m.avg_latency_ms:.0f}ms",
        )
    console.print(table)


def cmd_demo(args: argparse.Namespace) -> int:
    names = ["direct_deepseek", "react_deepseek", "strict_deepseek"] if args.real else DEMO_CONFIGS
    if args.real:
        console.print("[bold yellow]真实模式：将调用 DeepSeek API，可能产生费用。[/bold yellow]")
    runs = []
    for name in names:
        cfg = load_config(PROJECT_ROOT / "configs" / f"{name}.yaml")
        console.print(f"\n[bold cyan]=== {cfg.name} ===[/bold cyan]")
        try:
            run = run_evaluation(
                cfg,
                limit=args.limit,
                workers=args.workers,
                progress=_run_progress,
            )
        except Exception as exc:  # noqa: BLE001 - user-facing setup errors
            console.print(f"[bold red]实验启动失败:[/bold red] {type(exc).__name__}: {exc}")
            return 1
        runs.append(run)

    markdown = render_comparison(runs)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output = PROJECT_ROOT / "runs" / f"comparison_{stamp}.md"
    output.write_text(markdown, encoding="utf-8")
    console.print("\n")
    _print_comparison(runs)
    console.print(f"\n对比报告: [green]{output}[/green]")
    if args.real:
        console.print("[green]以上为真实 DeepSeek 结果。[/green]")
    else:
        console.print("[yellow]提醒：demo 使用 MockLLM，数字仅用于验证评测链路。真实效果请运行 `python -m agent_eval.cli demo --real`。[/yellow]")
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    runs = [load_run(run_id) for run_id in args.run_ids]
    markdown = render_comparison(runs)
    if args.output:
        output = Path(args.output)
        if not output.is_absolute():
            output = PROJECT_ROOT / output
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output = PROJECT_ROOT / "runs" / f"comparison_{stamp}.md"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(markdown, encoding="utf-8")
    _print_comparison(runs)
    console.print(f"对比报告: [green]{output}[/green]")
    return 0


def cmd_tasks(args: argparse.Namespace) -> int:
    tasks = load_tasks(PROJECT_ROOT / "data" / "tasks")
    table = Table(title=f"数据集：{len(tasks)} 题")
    table.add_column("id")
    table.add_column("标题")
    table.add_column("难度")
    table.add_column("标签")
    table.add_column("隐藏用例", justify="right")
    for task in tasks:
        table.add_row(task.id, task.title, task.difficulty, ", ".join(task.tags), str(len(task.cases)))
    console.print(table)
    return 0


def cmd_configs(args: argparse.Namespace) -> int:
    for path in sorted((PROJECT_ROOT / "configs").glob("*.yaml")):
        console.print(f"- {path.stem:<24} {path.relative_to(PROJECT_ROOT)}")
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    """Self-check: deps, dataset, sandbox and grader in ~2 seconds."""
    import importlib

    checks: list[tuple[str, bool, str]] = []

    checks.append(("Python >= 3.11", sys.version_info >= (3, 11), sys.version.split()[0]))
    for module in ("langgraph", "pydantic", "fastapi", "openai", "yaml"):
        try:
            importlib.import_module(module)
            checks.append((f"import {module}", True, "ok"))
        except Exception as exc:  # noqa: BLE001
            checks.append((f"import {module}", False, str(exc)))

    try:
        tasks = load_tasks(PROJECT_ROOT / "data" / "tasks")
        checks.append(("dataset loads", True, f"{len(tasks)} tasks"))
    except Exception as exc:  # noqa: BLE001
        tasks = []
        checks.append(("dataset loads", False, str(exc)))

    result = run_python("print('sandbox-ok')", timeout_s=5)
    checks.append(("sandbox executes code", result.ok and "sandbox-ok" in result.stdout, result.stdout.strip()))

    if tasks:
        task = tasks[0]
        if task.reference_solution:
            good = grade_solution(task.reference_solution, task)
            checks.append(("grader accepts reference", good.passed, f"{sum(c.passed for c in good.case_results)}/{len(good.case_results)} cases"))
        if task.wrong_solution:
            bad = grade_solution(task.wrong_solution, task)
            checks.append(("grader rejects wrong answer", not bad.passed, f"{sum(c.passed for c in bad.case_results)}/{len(bad.case_results)} cases"))

    table = Table(title="环境自检")
    table.add_column("检查项")
    table.add_column("结果")
    table.add_column("详情")
    ok = True
    for name, passed, detail in checks:
        ok = ok and passed
        table.add_row(name, "[green]PASS[/green]" if passed else "[red]FAIL[/red]", str(detail)[:80])
    console.print(table)
    if ok:
        console.print("[bold green]全部通过。可以运行 `python -m agent_eval.cli demo`。[/bold green]")
        return 0
    console.print("[bold red]存在失败项，请先修复。[/bold red]")
    return 1


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run("agent_eval.api.app:app", host=args.host, port=args.port, reload=args.reload)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="agent-eval", description="Lightweight code-agent evaluation harness")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run one experiment from a YAML config")
    run.add_argument("-c", "--config", required=True, help="e.g. configs/react_mock.yaml")
    run.add_argument("--task", action="append", help="task id (repeatable); default all")
    run.add_argument("--limit", type=int, default=0, help="only run the first N selected tasks")
    run.add_argument("--workers", type=int, default=None, help="override config workers")
    run.add_argument("--quiet", action="store_true")
    run.set_defaults(func=cmd_run)

    demo = sub.add_parser("demo", help="run mock configs and produce a comparison")
    demo.add_argument("--limit", type=int, default=0)
    demo.add_argument("--workers", type=int, default=1)
    demo.add_argument("--real", action="store_true", help="run the three real DeepSeek configs (costs money)")
    demo.set_defaults(func=cmd_demo)

    compare = sub.add_parser("compare", help="compare two or more completed runs")
    compare.add_argument("run_ids", nargs="+")
    compare.add_argument("-o", "--output")
    compare.set_defaults(func=cmd_compare)

    tasks = sub.add_parser("tasks", help="list dataset tasks")
    tasks.set_defaults(func=cmd_tasks)

    configs = sub.add_parser("configs", help="list experiment configs")
    configs.set_defaults(func=cmd_configs)

    doctor = sub.add_parser("doctor", help="verify dependencies, sandbox and grader")
    doctor.set_defaults(func=cmd_doctor)

    serve = sub.add_parser("serve", help="start the FastAPI server")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--reload", action="store_true")
    serve.set_defaults(func=cmd_serve)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    started = time.perf_counter()
    code = args.func(args)
    console.print(f"[dim]elapsed {time.perf_counter() - started:.2f}s[/dim]")
    return code


if __name__ == "__main__":
    raise SystemExit(main())