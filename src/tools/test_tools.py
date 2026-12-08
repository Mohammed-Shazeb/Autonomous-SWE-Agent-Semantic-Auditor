"""Execute the Python benchmark in a disposable test worker."""

from __future__ import annotations

import csv
import io
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import uuid
from pathlib import Path

from .repo_tools import SKIP_DIRS

IMAGE = "semantic-auditor-worker:local"
BUILD_HINT = f"Build the local worker with: docker build -t {IMAGE} worker"
TEST_TIMEOUT_SECONDS = 120
STDOUT_TAIL_CHARS = 2000
STDERR_MAX_CHARS = 2000
_OUTPUT_TAIL_BYTES = 8192
_MAX_SOURCE_FILES = 512
_MAX_SOURCE_BYTES = 16 * 1024 * 1024
_SUMMARY_COUNT = re.compile(r"(\d+) (passed|failed|errors?|skipped|xfailed|xpassed)\b")
_SUMMARY_LINE = re.compile(r"^=+\s+(.+?) in [\d.]+s(?: \([^)]+\))?\s+=+$")


def _parse_counts(stdout: str) -> dict:
    counts = {"passed": 0, "failed": 0, "errors": 0, "skipped": 0}
    for line in reversed(stdout.splitlines()):
        summary = _SUMMARY_LINE.fullmatch(line.strip())
        if summary:
            for number, label in _SUMMARY_COUNT.findall(summary.group(1)):
                key = "errors" if label == "error" else label
                if key in counts:
                    counts[key] += int(number)
            break
    counts["total_ran"] = counts["passed"] + counts["failed"]
    return counts


def _failure(error: str, detail: str) -> dict:
    return {
        "exit_code": -1, "stdout": "", "stderr": detail, "error": error,
        "detail": detail, "stdout_truncated": False, **_parse_counts(""),
    }


def _is_link(path: Path) -> bool:
    info = path.lstat()
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


def _stage_python(target: Path, workspace: Path) -> str:
    """Copy only regular Python sources; the original checkout is never mounted."""
    if _is_link(target) or not (target.is_dir() or target.is_file()):
        raise ValueError("Expected a benchmark directory or Python test file.")
    if target.is_file() and target.suffix != ".py":
        raise ValueError("A single-file test target must be a Python file.")
    root = target if target.is_dir() else target.parent
    workspace.mkdir(mode=0o755)
    count = size = 0

    def raise_walk_error(exc: OSError) -> None:
        raise exc

    for directory, dirs, files in os.walk(root, onerror=raise_walk_error):
        source_dir = Path(directory)
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS and not d.startswith(".")
                   and not _is_link(source_dir / d)]
        for name in files:
            source = source_dir / name
            if source.suffix != ".py" or name.startswith("."):
                continue
            info = source.lstat()
            if not stat.S_ISREG(info.st_mode) or _is_link(source):
                raise ValueError(f"Test source must be a regular file: {source.relative_to(root)}")
            count += 1
            size += info.st_size
            if count > _MAX_SOURCE_FILES or size > _MAX_SOURCE_BYTES:
                raise ValueError("Python sources exceed the worker staging limit.")
            destination = workspace / source.relative_to(root)
            destination.parent.mkdir(parents=True, exist_ok=True)
            # Open private copies; never share a hardlink with the source repository.
            shutil.copyfile(source, destination)
            destination.chmod(0o644)
    # The bind mount starts at /case. Its unprivileged UID must be able to
    # traverse these private copies even when the host process uses umask 077.
    for directory, _, _ in os.walk(workspace):
        Path(directory).chmod(0o755)
    return "." if target.is_dir() else f"./{target.name}"


def _docker_command(docker: str, workspace: Path, name: str, pytest_args: list[str]) -> list[str]:
    # Docker parses --mount values as CSV, including paths containing commas.
    mount = io.StringIO()
    csv.writer(mount, lineterminator="").writerow(
        ["type=bind", f"source={workspace}", "target=/case", "readonly"]
    )
    command = [
        docker, "run", "--rm", "--pull=never", "--name", name, "--network=none",
        "--read-only", "--user=65534:65534", "--cap-drop=ALL",
        "--security-opt=no-new-privileges", "--cpus=1", "--memory=256m",
        "--memory-swap=256m", "--pids-limit=64", "--ulimit=nofile=256:256",
        "--tmpfs", "/tmp:rw,nosuid,nodev,noexec,size=32m,mode=1777",
        "--log-driver=none", "--mount", mount.getvalue(), "--workdir=/case",
    ]
    # Docker can inject credential-bearing proxy URLs from its client config.
    for key in ("HTTP_PROXY", "HTTPS_PROXY", "FTP_PROXY", "ALL_PROXY", "NO_PROXY"):
        command.extend(["--env", f"{key}=", "--env", f"{key.lower()}="])
    # The daemon's own timer also stops the worker if the client disconnects.
    return [*command, IMAGE, f"{TEST_TIMEOUT_SECONDS}s",
            "python", "-I", "-B", "-m", "pytest", *pytest_args]


def _read_tail(stream, tail: bytearray) -> None:
    with stream:
        while chunk := stream.read(8192):
            tail.extend(chunk)
            del tail[:-_OUTPUT_TAIL_BYTES]


def _capture(command: list[str], cwd: Path, env: dict | None) -> tuple[int, str, str]:
    """Drain both pipes continuously while retaining at most 8 KiB from each."""
    with subprocess.Popen(command, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE) as process:
        stdout, stderr = bytearray(), bytearray()
        readers = [
            threading.Thread(target=_read_tail, args=(stream, tail), daemon=True)
            for stream, tail in ((process.stdout, stdout), (process.stderr, stderr))
        ]
        for reader in readers:
            reader.start()
        try:
            exit_code = process.wait(timeout=TEST_TIMEOUT_SECONDS)
        except BaseException:
            process.kill()
            process.wait()
            raise
        finally:
            for reader in readers:
                reader.join(timeout=1)
    return exit_code, stdout.decode("utf-8", "replace"), stderr.decode("utf-8", "replace")


def _local_env() -> dict[str, str]:
    allowed = ("PATH", "SystemRoot", "WINDIR", "TEMP", "TMP", "TMPDIR", "COMSPEC", "PATHEXT")
    return {**{k: os.environ[k] for k in allowed if k in os.environ},
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1", "PYTHONIOENCODING": "utf-8"}


def suite_passed(result: dict | None) -> bool:
    """Require a successful run with evidence that at least one test passed."""
    if not result or result.get("error") or result.get("exit_code") != 0:
        return False
    passed = result.get("passed")
    return (
        type(passed) is int and passed > 0
        and result.get("total_ran") == passed
        and result.get("failed") == 0 and result.get("errors", 0) == 0
    )


def run_tests(repo_path: str, test_filter: str | None = None) -> dict:
    """Run pytest in Docker by default, or in an explicitly trusted local fixture."""
    backend = os.environ.get("AUDITOR_TEST_BACKEND", "docker")
    if backend not in ("docker", "local"):
        return _failure("invalid_backend", "AUDITOR_TEST_BACKEND must be docker or local.")
    docker = shutil.which("docker") if backend == "docker" else None
    if backend == "docker" and not docker:
        return _failure("worker_unavailable", f"Docker CLI unavailable. {BUILD_HINT}")

    name = f"semantic-auditor-{uuid.uuid4().hex}"
    try:
        with tempfile.TemporaryDirectory(prefix="semantic-auditor-test-") as temp:
            workspace = Path(temp).resolve() / "case"
            target = _stage_python(Path(repo_path).absolute(), workspace)
            args = ["-c", "/dev/null" if docker else os.devnull, "--rootdir=.",
                    "-v", "--tb=short", "-p", "no:cacheprovider", "--color=no"]
            if test_filter:
                args.extend(["-k", test_filter])
            args.append(target)
            if docker:
                command = _docker_command(docker, workspace, name, args)
            else:
                command = [sys.executable, "-I", "-B", "-m", "pytest", *args]
            try:
                code, stdout, stderr = _capture(command, workspace, None if docker else _local_env())
            except (subprocess.TimeoutExpired, KeyboardInterrupt):
                # Killing the Docker client does not stop its daemon-owned container.
                if docker:
                    subprocess.run([docker, "rm", "--force", name], stdin=subprocess.DEVNULL,
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                   timeout=10, check=False)
                raise
    except subprocess.TimeoutExpired:
        return _failure("timeout", f"Test worker exceeded its {TEST_TIMEOUT_SECONDS}s time limit.")
    except (OSError, ValueError) as exc:
        return _failure("worker_error", str(exc))

    if docker and code == 124:
        return _failure("timeout", f"Test worker exceeded its {TEST_TIMEOUT_SECONDS}s time limit.")
    if docker and code in (125, 126, 127):
        return _failure("worker_unavailable", f"{stderr[-1000:]}\n{BUILD_HINT}")
    if code < 0 or code > 5:
        return _failure("worker_error", f"Test worker exited with code {code}. {stderr[-1000:]}")
    return {
        "exit_code": code, "stdout": stdout[-STDOUT_TAIL_CHARS:],
        "stderr": stderr[-STDERR_MAX_CHARS:], "error": None,
        "stdout_truncated": len(stdout) > STDOUT_TAIL_CHARS,
        **_parse_counts(stdout),
    }
