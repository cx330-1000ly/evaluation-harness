"""Hidden-test grading for a candidate solution.

The candidate module and the test harness run in a *separate* Python process
from the agent. The child writes a JSON verdict file that the parent reads
back. This keeps a crashing / looping candidate from taking down the API server.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from agent_eval.models import CaseResult, GradeResult, Task
from agent_eval.sandbox.executor import clean_env

_GRADER_SOURCE = r'''
import json
import time
import traceback
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULT = HERE / "result.json"


def write_result(payload):
    RESULT.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def normalize(value):
    if isinstance(value, tuple):
        return [normalize(v) for v in value]
    if isinstance(value, set):
        return sorted((normalize(v) for v in value), key=repr)
    if isinstance(value, dict):
        return {str(k): normalize(v) for k, v in value.items()}
    if isinstance(value, list):
        return [normalize(v) for v in value]
    return value


def matches(actual, expected):
    a, e = normalize(actual), normalize(expected)
    if isinstance(e, bool) or isinstance(a, bool):
        return isinstance(a, bool) and isinstance(e, bool) and a == e
    if isinstance(e, (int, float)) and isinstance(a, (int, float)):
        return abs(float(a) - float(e)) <= 1e-6
    if isinstance(e, list) and isinstance(a, list):
        return len(a) == len(e) and all(matches(x, y) for x, y in zip(a, e))
    if isinstance(e, dict) and isinstance(a, dict):
        return set(a) == set(e) and all(matches(a[k], e[k]) for k in e)
    return a == e


def main():
    spec_data = json.loads((HERE / "cases.json").read_text(encoding="utf-8"))
    cases = spec_data["cases"]
    entry = spec_data["entry_point"]
    results = []

    module = None
    import_error = None
    try:
        spec = importlib.util.spec_from_file_location("candidate_solution", HERE / "solution.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    except BaseException as exc:
        import_error = "".join(traceback.format_exception_only(type(exc), exc)).strip()

    fn = None
    if module is not None:
        fn = getattr(module, entry, None)
        if fn is None:
            import_error = f"entry point {entry!r} not found in submitted code"

    for index, case in enumerate(cases):
        name = case.get("name") or f"case_{index + 1}"
        started = time.perf_counter()
        if fn is None:
            results.append({
                "name": name,
                "passed": False,
                "duration_ms": 0.0,
                "error": import_error or "solution could not be loaded",
                "actual_repr": None,
            })
            continue
        try:
            actual = fn(*case.get("args", []), **(case.get("kwargs") or {}))
            passed = matches(actual, case["expected"])
            results.append({
                "name": name,
                "passed": bool(passed),
                "duration_ms": round((time.perf_counter() - started) * 1000, 2),
                "error": None if passed else "output mismatch",
                "actual_repr": repr(actual)[:300],
            })
        except BaseException as exc:
            results.append({
                "name": name,
                "passed": False,
                "duration_ms": round((time.perf_counter() - started) * 1000, 2),
                "error": "".join(traceback.format_exception_only(type(exc), exc)).strip()[:500],
                "actual_repr": None,
            })

    write_result({"import_error": import_error, "case_results": results})


try:
    main()
except BaseException as exc:
    try:
        write_result({
            "import_error": "".join(traceback.format_exception_only(type(exc), exc)).strip(),
            "case_results": [],
        })
    except BaseException:
        pass
    raise
'''


def _default_timeout(task: Task) -> float:
    # Enough headroom for a few slow cases, but a loop still gets killed.
    return max(5.0, task.time_limit_s * 2 + 2)


def grade_solution(code: str, task: Task, timeout_s: float | None = None) -> GradeResult:
    """Run all hidden cases for ``task`` against ``code`` in a child process."""
    started = time.perf_counter()
    workdir = Path(tempfile.mkdtemp(prefix="agent_eval_grade_"))
    limit = timeout_s if timeout_s is not None else _default_timeout(task)
    try:
        (workdir / "solution.py").write_text(code or "", encoding="utf-8")
        (workdir / "grade_runner.py").write_text(_GRADER_SOURCE, encoding="utf-8")
        cases_payload = {
            "entry_point": task.entry_point,
            "cases": [
                {
                    "name": case.name or f"case_{i + 1}",
                    "args": case.args,
                    "kwargs": case.kwargs,
                    "expected": case.expected,
                }
                for i, case in enumerate(task.cases)
            ],
        }
        (workdir / "cases.json").write_text(
            json.dumps(cases_payload, ensure_ascii=False), encoding="utf-8"
        )

        cmd = [sys.executable, "-s", "-X", "utf8", "grade_runner.py"]
        kwargs: dict = {}
        if os.name == "nt":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        proc = subprocess.run(
            cmd,
            cwd=str(workdir),
            env=clean_env(),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=limit,
            **kwargs,
        )
        duration_ms = round((time.perf_counter() - started) * 1000, 2)

        payload = None
        result_file = workdir / "result.json"
        if result_file.exists():
            try:
                payload = json.loads(result_file.read_text(encoding="utf-8"))
            except Exception:
                payload = None

        if payload is None:
            detail = (proc.stderr or proc.stdout or "grader produced no verdict")[-800:]
            return GradeResult(
                passed=False,
                case_results=[
                    CaseResult(
                        name=case.name or f"case_{i + 1}",
                        passed=False,
                        error="grader crashed: " + detail.strip(),
                    )
                    for i, case in enumerate(task.cases)
                ],
                error="grader crashed",
                duration_ms=duration_ms,
            )

        case_results = [CaseResult.model_validate(item) for item in payload.get("case_results", [])]
        # A missing verdict for a case (hard crash mid-way) counts as a failure.
        if len(case_results) < len(task.cases):
            for i in range(len(case_results), len(task.cases)):
                case_results.append(
                    CaseResult(
                        name=task.cases[i].name or f"case_{i + 1}",
                        passed=False,
                        error="no verdict produced",
                    )
                )
        passed_count = sum(1 for c in case_results if c.passed)
        return GradeResult(
            passed=passed_count == len(task.cases) and payload.get("import_error") is None,
            case_results=case_results,
            error=payload.get("import_error"),
            duration_ms=duration_ms,
        )
    except subprocess.TimeoutExpired:
        duration_ms = round((time.perf_counter() - started) * 1000, 2)
        return GradeResult(
            passed=False,
            case_results=[
                CaseResult(
                    name=case.name or f"case_{i + 1}",
                    passed=False,
                    error="task timeout",
                )
                for i, case in enumerate(task.cases)
            ],
            error="grading timed out",
            duration_ms=duration_ms,
        )
    finally:
        shutil.rmtree(workdir, ignore_errors=True)