import os

from agent_eval.sandbox.executor import run_python


def test_runs_code_in_fresh_process():
    result = run_python("print(6 * 7)")
    assert result.ok
    assert result.stdout.strip() == "42"
    assert result.exit_code == 0
    assert not result.timed_out


def test_captures_stderr_and_nonzero_exit():
    result = run_python("import sys\nprint('oops', file=sys.stderr)\nsys.exit(3)")
    assert not result.ok
    assert result.exit_code == 3
    assert "oops" in result.stderr


def test_timeout_kills_infinite_loop():
    result = run_python("while True:\n    pass", timeout_s=0.6)
    assert result.timed_out
    assert not result.ok


def test_utf8_output():
    result = run_python("print('中文输出测试')")
    assert result.ok
    assert "中文输出测试" in result.stdout


def test_secret_env_is_not_leaked(monkeypatch):
    monkeypatch.setenv("MY_TEST_SECRET", "super-secret")
    result = run_python("import os\nprint(os.environ.get('MY_TEST_SECRET'))")
    assert result.ok
    assert result.stdout.strip() == "None"