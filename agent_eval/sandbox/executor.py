"""Process-level sandbox used by the ``run_python`` tool and the grader.

Design notes
------------
* Every snippet runs in a fresh temporary directory with a fresh interpreter.
* Wall-clock timeout + process-tree kill prevents a single infinite loop from
  freezing the whole evaluation.
* Output is truncated so a runaway ``print`` cannot exhaust memory.
* This is *process isolation*, not a security boundary. A production harness
  that evaluates untrusted code should run the same interface inside Docker /
  firejail / a dedicated VM. Windows job objects or Linux cgroups/seccomp would
  add CPU/memory/network enforcement.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path


@dataclass
class ExecResult:
    ok: bool
    exit_code: int | None
    stdout: str
    stderr: str
    timed_out: bool
    duration_ms: float
    workdir: str | None = None


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n...[truncated {len(text) - limit} chars]"


def clean_env() -> dict[str, str]:
    """Pass only what a Python child needs, plus UTF-8 settings.

    Notably this drops API keys and other secrets inherited from the parent
    process, so generated code cannot trivially read them from ``os.environ``.
    """
    path = os.environ.get("PATH", "")
    env = {
        "PATH": path,
        "PYTHONUTF8": "1",
        "PYTHONIOENCODING": "utf-8",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    for name in ("SYSTEMROOT", "TEMP", "TMP", "HOME", "USERPROFILE"):
        if name in os.environ:
            env[name] = os.environ[name]
    return env


def _kill_tree(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    if os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                capture_output=True,
                timeout=10,
            )
        except Exception:
            pass
    else:
        try:
            os.killpg(os.getpgid(proc.pid), 9)
        except Exception:
            pass
    try:
        proc.kill()
    except Exception:
        pass


def run_python(
    code: str,
    timeout_s: float = 5.0,
    *,
    extra_files: dict[str, str] | None = None,
    stdin_text: str | None = None,
    max_output_chars: int = 20_000,
    keep_workdir: bool = False,
) -> ExecResult:
    workdir = Path(tempfile.mkdtemp(prefix="agent_eval_exec_"))
    try:
        (workdir / "main.py").write_text(code, encoding="utf-8")
        for name, content in (extra_files or {}).items():
            target = workdir / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")

        cmd = [sys.executable, "-s", "-X", "utf8", "main.py"]
        kwargs: dict = {}
        if os.name == "nt":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        else:
            kwargs["start_new_session"] = True

        started = time.perf_counter()
        proc = subprocess.Popen(
            cmd,
            cwd=str(workdir),
            env=clean_env(),
            stdin=subprocess.PIPE if stdin_text is not None else subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            **kwargs,
        )
        timed_out = False
        try:
            stdout, stderr = proc.communicate(input=stdin_text, timeout=timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = True
            _kill_tree(proc)
            try:
                stdout, stderr = proc.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                stdout, stderr = "", "process did not exit after kill"
        duration_ms = (time.perf_counter() - started) * 1000

        return ExecResult(
            ok=(not timed_out and proc.returncode == 0),
            exit_code=proc.returncode,
            stdout=_truncate(stdout or "", max_output_chars),
            stderr=_truncate(stderr or "", max_output_chars),
            timed_out=timed_out,
            duration_ms=round(duration_ms, 2),
            workdir=str(workdir) if keep_workdir else None,
        )
    finally:
        if not keep_workdir:
            shutil.rmtree(workdir, ignore_errors=True)


def format_exec_result(result: ExecResult) -> str:
    """Compact, model-friendly rendering of an execution result."""
    if result.timed_out:
        head = f"TIMEOUT after {result.duration_ms:.0f} ms"
    else:
        head = f"exit_code={result.exit_code} in {result.duration_ms:.0f} ms"
    parts = [head]
    if result.stdout.strip():
        parts.append("--- stdout ---\n" + result.stdout.rstrip())
    if result.stderr.strip():
        parts.append("--- stderr ---\n" + result.stderr.rstrip())
    return "\n".join(parts)