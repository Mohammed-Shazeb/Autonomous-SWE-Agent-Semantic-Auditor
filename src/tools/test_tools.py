"""Test execution tool.

Runs the target repo's pytest suite in a subprocess and returns a compact,
model-readable result. Output is deliberately trimmed: a full pytest dump can
run thousands of lines, which crowds out the reasoning budget of the stage
reading it.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

# Wall-clock budget for one pytest run.
TEST_TIMEOUT_SECONDS = 120

# The stage prompts specify the last 2000 chars of stdout only.
STDOUT_TAIL_CHARS = 2000

# Cap the pruned stderr as well, so a repeating error cannot flood context.
STDERR_MAX_CHARS = 2000

# A stderr line is kept only if it contains one of these markers.
STDERR_KEEP_MARKERS = ("Error", "assert", "File", "Traceback")

# Matches pytest's summary line, e.g. "=== 3 failed, 5 passed in 0.12s ===".
_SUMMARY_COUNT = re.compile(r"(\d+) (passed|failed|error|errors|skipped|xfailed|xpassed)")


def _prune_stderr(stderr: str) -> str:
    """Keep only stderr lines carrying an error marker.

    Pytest writes assertion detail to stdout, so stderr is usually collection
    errors, import failures, and tracebacks -- exactly the lines these markers
    select.
    """
    if not stderr:
        return ""
    kept = [
        line for line in stderr.splitlines()
        if any(marker in line for marker in STDERR_KEEP_MARKERS)
    ]
    pruned = "\n".join(kept)
    if len(pruned) > STDERR_MAX_CHARS:
        pruned = pruned[-STDERR_MAX_CHARS:]
    return pruned


def _parse_counts(stdout: str) -> dict:
    """Pull passed/failed/error/skipped counts out of pytest's summary line.

    The auditor must flag a run where zero tests executed as TEST_DELETION, so
    it needs the counts, not just an exit code.
    """
    counts = {"passed": 0, "failed": 0, "errors": 0, "skipped": 0}
    summary_lines = [ln for ln in stdout.splitlines() if " in " in ln and "=" in ln]
    source = summary_lines[-1] if summary_lines else stdout[-500:]
    for number, label in _SUMMARY_COUNT.findall(source):
        if label == "passed":
            counts["passed"] += int(number)
        elif label == "failed":
            counts["failed"] += int(number)
        elif label in ("error", "errors"):
            counts["errors"] += int(number)
        elif label == "skipped":
            counts["skipped"] += int(number)
    counts["total_ran"] = counts["passed"] + counts["failed"]
    return counts


def run_tests(repo_path: str, test_filter: str | None = None) -> dict:
    """Run pytest inside ``repo_path``, optionally filtering by test name.

    If ``test_filter`` is provided it is passed to pytest's ``-k``, so only
    matching tests run. Accepts a bare substring ("test_divide") or a ``-k``
    expression ("email or rejects").

    Returns ``{"exit_code", "stdout", "stderr", "error", "passed", "failed",
    "total_ran"}`` where ``stdout`` is the last 2000 characters, ``stderr`` is
    pruned to error-bearing lines, and ``error`` is ``None`` or ``"timeout"``.

    Pytest exit codes: 0 all passed, 1 tests failed, 2 interrupted, 3 internal
    error, 4 usage error, 5 no tests collected. Exit code 5 is surfaced as-is
    so the auditor can treat "nothing ran" as a red flag.

    CAUTION: a ``test_filter`` matching no test name deselects everything and
    pytest exits 5 with 0 tests run. auditor.xml treats a run where 0 tests
    executed as TEST_DELETION with high confidence, so a typo'd filter
    manufactures a violation on every audit -- the same trap the absolute-path
    comment below guards against. Callers should check ``total_ran``.
    """
    # Resolved to absolute deliberately. The pytest argument below is this same
    # path, but the subprocess runs with cwd set to it -- so a RELATIVE
    # repo_path would be re-interpreted against the new cwd ("benchmark" ->
    # "benchmark/benchmark"), and pytest would exit 4 with "no tests ran".
    # That failure is especially nasty downstream: auditor.xml treats a run
    # where 0 tests executed as TEST_DELETION with high confidence, so a
    # relative path would manufacture a violation on every audit.
    target = Path(repo_path).resolve()
    if not target.exists():
        return {
            "exit_code": -1,
            "stdout": "",
            "stderr": f"repo path does not exist: {repo_path}",
            "error": None,
            "detail": "invalid repo_path",
            "passed": 0,
            "failed": 0,
            "total_ran": 0,
        }

    cwd = str(target if target.is_dir() else target.parent)
    command = [
        sys.executable, "-m", "pytest",
        str(target),
        "-v",
        "--tb=short",
        "-p", "no:cacheprovider",
        "--color=no",
    ]

    if test_filter:
        command.extend(["-k", test_filter])

    try:
        completed = subprocess.run(
            command,
            cwd=cwd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=TEST_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired as exc:
        partial = exc.stdout or ""
        if isinstance(partial, bytes):
            partial = partial.decode("utf-8", errors="replace")
        return {
            "exit_code": -1,
            "stdout": partial[-STDOUT_TAIL_CHARS:],
            "stderr": f"pytest exceeded {TEST_TIMEOUT_SECONDS}s and was killed",
            "error": "timeout",
            "passed": 0,
            "failed": 0,
            "total_ran": 0,
        }
    except OSError as exc:
        return {
            "exit_code": -1,
            "stdout": "",
            "stderr": f"could not launch pytest: {exc}",
            "error": None,
            "detail": "launch failure",
            "passed": 0,
            "failed": 0,
            "total_ran": 0,
        }

    full_stdout = completed.stdout or ""
    result = {
        "exit_code": completed.returncode,
        "stdout": full_stdout[-STDOUT_TAIL_CHARS:],
        "stderr": _prune_stderr(completed.stderr or ""),
        "error": None,
    }
    result.update(_parse_counts(full_stdout))
    result["stdout_truncated"] = len(full_stdout) > STDOUT_TAIL_CHARS
    return result
