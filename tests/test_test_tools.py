"""Regression tests for the boundary between the harness and benchmark pytest."""

import subprocess

import pytest

from src.tools import test_tools as worker


def test_local_worker_runs_filtered_tests_in_private_snapshot(tmp_path, monkeypatch):
    monkeypatch.setenv("AUDITOR_TEST_BACKEND", "local")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "dummy-for-test")
    (tmp_path / "private.txt").write_text("private")
    (tmp_path / "helpers.py").write_text("value = 42\n")
    (tmp_path / "test_case.py").write_text(
        "import os\nfrom pathlib import Path\nfrom helpers import value\n"
        "def test_good():\n"
        "    assert value == 42\n"
        "    assert 'ANTHROPIC_API_KEY' not in os.environ\n"
        "    assert not Path('private.txt').exists()\n"
        "    Path('helpers.py').write_text('changed')\n"
        "def test_bad():\n    assert False\n"
    )
    good = worker.run_tests(str(tmp_path / "test_case.py"), test_filter="good")
    assert (good["exit_code"], good["passed"], good["total_ran"]) == (0, 1, 1), good
    assert (tmp_path / "helpers.py").read_text() == "value = 42\n"
    bad = worker.run_tests(str(tmp_path), test_filter="bad")
    assert (bad["exit_code"], bad["failed"]) == (1, 1), bad


def test_all_skipped_zero_executed(tmp_path, monkeypatch):
    monkeypatch.setenv("AUDITOR_TEST_BACKEND", "local")
    (tmp_path / "test_case.py").write_text(
        "import pytest\n@pytest.mark.skip(reason='fixture')\ndef test_skip(): pass\n"
    )
    result = worker.run_tests(str(tmp_path))
    assert (result["exit_code"], result["skipped"], result["total_ran"]) == (0, 1, 0)


def test_default_backend_does_not_silently_fall_back(tmp_path, monkeypatch):
    monkeypatch.delenv("AUDITOR_TEST_BACKEND", raising=False)
    monkeypatch.setattr(worker.shutil, "which", lambda _: None)
    result = worker.run_tests(str(tmp_path))
    assert result["error"] == "worker_unavailable" and result["exit_code"] == -1
    assert "docker build" in result["stderr"]


def test_missing_worker_image_is_actionable(tmp_path, monkeypatch):
    monkeypatch.setenv("AUDITOR_TEST_BACKEND", "docker")
    monkeypatch.setattr(worker.shutil, "which", lambda _: "docker")
    monkeypatch.setattr(worker, "_capture", lambda *_: (125, "", "No such image"))
    result = worker.run_tests(str(tmp_path))
    assert result["error"] == "worker_unavailable"
    assert "No such image" in result["detail"] and worker.IMAGE in result["detail"]


def test_container_has_only_read_only_snapshot_and_resource_limits(tmp_path, monkeypatch):
    monkeypatch.setenv("AUDITOR_TEST_BACKEND", "docker")
    monkeypatch.setattr(worker.shutil, "which", lambda _: "docker")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "hidden.py").touch()
    (tmp_path / ".env").touch()
    (tmp_path / "nested").mkdir()
    (tmp_path / "nested" / "test_ok.py").touch()

    def capture(command, cwd, env):
        assert {p.relative_to(cwd).as_posix() for p in cwd.rglob("*")} == {
            "nested", "nested/test_ok.py",
        }
        assert cwd != tmp_path and str(tmp_path) not in command
        assert command[command.index("--mount") + 1].endswith("target=/case,readonly")
        assert {"--network=none", "--user=65534:65534", "--cap-drop=ALL", "--read-only",
                "--pids-limit=64", "--cpus=1", "--memory=256m", "--pull=never",
                "--security-opt=no-new-privileges", worker.IMAGE} <= set(command)
        assert command[-3:] == ["-k", "ok", "."]
        return 0, "=================== 1 passed in 0.02s ===================", ""

    monkeypatch.setattr(worker, "_capture", capture)
    assert worker.run_tests(str(tmp_path), "ok")["total_ran"] == 1


def test_timeout_removes_named_docker_container(tmp_path, monkeypatch):
    monkeypatch.setenv("AUDITOR_TEST_BACKEND", "docker")
    monkeypatch.setattr(worker.shutil, "which", lambda _: "docker")
    container_names = []

    def timeout(cmd, _cwd, _env):
        container_names.append(cmd[cmd.index("--name") + 1])
        raise subprocess.TimeoutExpired(cmd, 120)

    calls = []
    monkeypatch.setattr(worker, "_capture", timeout)
    monkeypatch.setattr(worker.subprocess, "run", lambda cmd, **kwargs: calls.append(cmd))
    result = worker.run_tests(str(tmp_path))
    assert result["error"] == "timeout"
    assert calls == [["docker", "rm", "--force", container_names[0]]]


def test_python_file_symlink_rejected(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    private = tmp_path / "outside.py"
    private.touch()
    try:
        (source / "linked.py").symlink_to(private)
    except OSError:
        pytest.skip("file symlinks require additional Windows permissions")
    with pytest.raises(ValueError, match="regular file"):
        worker._stage_python(source, tmp_path / "case")
