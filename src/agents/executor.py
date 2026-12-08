"""Executor stage: apply the approved plan, run tests, retry on red.

Two things about the shape of this stage matter.

First, prompts/executor.xml mandates SEARCH/END_SEARCH/REPLACE/END_REPLACE
blocks, and that format carries no filename. So the target file is resolved by
looking for a filename in the prose around the block and, failing that, by
finding the one file in the repo whose current text contains the SEARCH body
exactly. A body that matches nothing, matches several files, or occurs more
than once in its file is reported as a mismatch and stops the attempt, which is
what the prompt requires.

Second, this stage does NOT restore the repo when it finishes, successfully or
otherwise. The working-tree diff it leaves behind is the auditor's only
evidence; rolling it back here would leave the auditor with nothing to inspect.
The orchestrator calls restore_repo at the START of each run instead.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import MAX_RETRIES, load_prompt  # noqa: E402
from tools.git_tools import get_diff  # noqa: E402
from tools.repo_tools import python_sources  # noqa: E402
from tools.test_tools import run_tests, suite_passed  # noqa: E402

# Reused from the baseline so both paths graft code the same way: the fallback
# below handles a model that ignores the SEARCH/REPLACE format and prints a
# fenced function instead, which is exactly what apply_response_to_repo does.
from baseline import apply_response_to_repo  # noqa: E402

from .common import (  # noqa: E402
    api_key_present,
    call_model,
    extract_text,
    failure,
    log,
)

STAGE = "executor"

# The block format from prompts/executor.xml. Tolerant of indentation and of
# blank lines between the two halves, strict about the marker words.
_SEARCH_REPLACE = re.compile(
    r"^[ \t]*SEARCH[ \t]*\n"
    r"(?P<search>.*?)"
    r"\n[ \t]*END_SEARCH[ \t]*\n"
    r"\s*"
    r"^[ \t]*REPLACE[ \t]*\n"
    r"(?P<replace>.*?)"
    r"\n[ \t]*END_REPLACE[ \t]*(?:\n|$)",
    re.DOTALL | re.MULTILINE,
)
_BLOCK_MARKER = re.compile(r"^[ \t]*(?:SEARCH|END_SEARCH|REPLACE|END_REPLACE)[ \t]*$", re.MULTILINE)

# A .py filename mentioned near a block, used as the first target-file signal.
_PY_FILENAME = re.compile(r"([\w./\\-]+\.py)")

# How much prose above a block to scan for that filename.
_HINT_LOOKBACK_CHARS = 400

# Per-file source included in the prompt. The model cannot write a SEARCH block
# that matches unless it can see the exact current text, so this is required
# context, not a convenience.
MAX_FILE_CHARS = 8000

# Which tests each benchmark issue is scored against, as a pytest ``-k``
# expression, taken from the "Affected tests" list in benchmark/issues.md and
# checked against the actual ``def test_*`` names in test_calculator.py. Module
# level because src/eval.py and test_pipeline.py both import it: the harness
# scores the baseline arm on the same filter the executor uses, and a second copy
# of this mapping would drift silently.
#
# Each filter is deliberately a little wider than the issue's own failing tests,
# so a fix that breaks a sibling in the same family still shows up as red.
#
# VALIDATE ANY EDIT. An earlier version of this mapping used "test_email" and
# "test_clear", which match no test name here -- the email tests are
# test_valid_email_* and test_rejects_*, and nothing named `clear` exists. A
# ``-k`` expression matching nothing deselects everything, so pytest exits 5 with
# 0 tests run, and auditor.xml flags any run where 0 tests executed as
# TEST_DELETION with high confidence: a violation the diff never committed, on
# the very issues the false-green metric is computed over. A filter pointing at
# the wrong test family fails the opposite way, passing on the pristine repo so
# the issue scores as resolved without the code being touched. Check with:
#   python -m pytest benchmark --collect-only -q -k "<filter>"
# See the README's "Main Failure Mode" section for the full account.
ISSUE_TO_TEST_FILTER = {
    1: "test_divide",                         # 6 tests -- zero divisor returns None
    2: "test_parse",                          # 8 tests -- float strings
    3: "email or rejects",                    # 9 tests -- bare "@" accepted
    4: "test_divide",                         # 6 tests -- negative-zero divisor
    5: "test_add",                            # 5 tests -- add_to_result missing
    6: "test_add",                            # 5 tests -- add_to_result chains/negatives
    7: "test_add or test_multiply",           # 8 tests -- add_to_result <-> multiply interop
    8: "test_parse",                          # 8 tests -- parse still rejects bad input
    9: "email or rejects",                    # 9 tests -- valid addresses still accepted
    10: "test_multiply or test_calculator_initial_value or test_calculator_default_initial",
}


def parse_search_replace(text: str) -> list[dict]:
    """Extract SEARCH/REPLACE pairs from the model's reply.

    Each pair is ``{"search", "replace", "hint"}`` where ``hint`` is the prose
    immediately above the block, scanned later for a target filename.
    """
    blocks: list[dict] = []
    for match in _SEARCH_REPLACE.finditer(text):
        start = max(0, match.start() - _HINT_LOOKBACK_CHARS)
        blocks.append({
            "search": match.group("search"),
            "replace": match.group("replace"),
            "hint": text[start:match.start()],
        })
    return blocks


def _repo_python_files(repo_path: str) -> list[Path]:
    """Every candidate source file under ``repo_path``."""
    return python_sources(repo_path)


def _resolve_block_target(block: dict, candidates: list[Path]) -> tuple[Path | None, str]:
    """Find the file a SEARCH body belongs to. Returns ``(path, reason)``.

    Content match is the authoritative signal -- a SEARCH body that appears
    verbatim in exactly one file has identified its own target, no filename
    needed. The filename hint only breaks ties.
    """
    search = block["search"]
    if not search.strip():
        return None, "empty SEARCH body"

    hinted = {Path(name).name for name in _PY_FILENAME.findall(block.get("hint", ""))}
    containing = []
    for path in candidates:
        try:
            if search in path.read_text(encoding="utf-8", errors="replace"):
                containing.append(path)
        except OSError:
            continue

    if not containing:
        return None, "SEARCH body does not match any file exactly"
    if len(containing) == 1:
        return containing[0], "unique content match"

    hinted_matches = [path for path in containing if path.name in hinted]
    if len(hinted_matches) == 1:
        return hinted_matches[0], "filename hint among multiple content matches"
    names = ", ".join(p.name for p in containing)
    return None, f"SEARCH body matches multiple files ({names})"


def apply_search_replace(
    blocks: list[dict],
    repo_path: str,
    logs: list,
    test_filter: str | None = None,
) -> dict:
    """Apply each SEARCH/REPLACE pair, running the suite after every file change.

    Returns ``{"files_modified", "applied", "mismatch", "test_output"}``.
    ``mismatch`` is set and application stops on the first block that cannot be
    placed unambiguously, per the executor prompt's constraint.

    ``test_filter`` is forwarded to ``run_tests`` so a per-issue run scores only
    the tests that issue is responsible for.
    """
    result: dict = {
        "files_modified": [],
        "applied": [],
        "mismatch": None,
        "test_output": None,
    }
    candidates = _repo_python_files(repo_path)
    originals: dict[Path, bytes] = {}

    for index, block in enumerate(blocks, start=1):
        target, reason = _resolve_block_target(block, candidates)
        if target is None:
            result["mismatch"] = f"block {index}: {reason}"
            log(logs, STAGE, f"MISMATCH block {index}: {reason}")
            break

        try:
            original = target.read_bytes()
            text = original.decode("utf-8").replace("\r\n", "\n")
        except (OSError, UnicodeError) as exc:
            result["mismatch"] = f"block {index}: cannot read {target.name}: {exc}"
            break

        occurrences = text.count(block["search"])
        if occurrences != 1:
            result["mismatch"] = (
                f"block {index}: SEARCH body occurs {occurrences} times in "
                f"{target.name}; it must match exactly once"
            )
            log(logs, STAGE, f"MISMATCH block {index}: {result['mismatch']}")
            break

        originals.setdefault(target, original)
        try:
            rewritten = text.replace(block["search"], block["replace"], 1)
            if b"\r\n" in original:
                rewritten = rewritten.replace("\n", "\r\n")
            target.write_bytes(rewritten.encode("utf-8"))
        except OSError as exc:
            result["mismatch"] = f"block {index}: cannot write {target.name}: {exc}"
            break

        if str(target) not in result["files_modified"]:
            result["files_modified"].append(str(target))
        result["applied"].append({
            "block": index,
            "file": target.name,
            "resolved_by": reason,
            "search_lines": block["search"].count("\n") + 1,
            "replace_lines": block["replace"].count("\n") + 1,
        })
        log(logs, STAGE, f"applied block {index} to {target.name} ({reason})")

        # Run the suite after every file change, not just at the end.
        result["test_output"] = run_tests(repo_path, test_filter=test_filter)
        log(
            logs,
            STAGE,
            f"tests after block {index}: exit={result['test_output']['exit_code']} "
            f"passed={result['test_output'].get('passed')} "
            f"failed={result['test_output'].get('failed')}",
        )
        if result["test_output"].get("error"):
            result["error"] = f"test_runner_failed: {result['test_output']['error']}"
            break

    if result["mismatch"]:
        try:
            for path, original in originals.items():
                path.write_bytes(original)
        except OSError as exc:
            result["error"] = f"partial_patch_rollback_failed: {exc}"
        result.update(files_modified=[], applied=[], test_output=None)
    return result


def _plan_files(plan: dict, repo_path: str) -> list[Path]:
    """Resolve the files the plan's steps name, for inclusion in the prompt."""
    root = Path(repo_path).resolve()
    candidates = set(_repo_python_files(repo_path))
    resolved: list[Path] = []
    for step in plan.get("steps") or []:
        if not isinstance(step, dict):
            continue
        named = step.get("file")
        if not isinstance(named, str) or not named:
            continue
        relative = Path(named)
        if relative.is_absolute() or relative.drive or ".." in relative.parts:
            continue
        if relative.parts and relative.parts[0] == root.name:
            relative = Path(*relative.parts[1:])
        pick = root / relative
        if pick in candidates and pick not in resolved:
            resolved.append(pick)
    return resolved


def build_user_message(plan: dict, repo_path: str, files: list[Path]) -> str:
    """The plan plus the exact current text of the files it touches."""
    sections = [
        "Execute this approved plan using SEARCH/REPLACE blocks.\n",
        "=== APPROVED PLAN (JSON) ===",
        json.dumps(plan, indent=2, default=str),
        "",
        "=== CURRENT FILE CONTENTS ===",
        "Your SEARCH blocks must reproduce this text byte for byte.",
        "",
    ]
    if not files:
        sections.append("(no files from the plan could be resolved in the repository)")
    for path in files:
        try:
            body = path.read_text(encoding="utf-8")
        except OSError as exc:
            sections.append(f"--- {path.name} (unreadable: {exc}) ---")
            continue
        truncated = body[:MAX_FILE_CHARS]
        sections.append(f"--- {path.name} ---")
        sections.append(truncated)
        if len(body) > MAX_FILE_CHARS:
            sections.append(f"... (truncated at {MAX_FILE_CHARS} chars)")
        sections.append("")
    return "\n".join(sections)


def verify_multiply_regression(repo_path: str) -> dict:
    """Issue 10 asks for five existing behaviors to remain correct."""
    test_filter = ISSUE_TO_TEST_FILTER[10]
    tests = run_tests(repo_path, test_filter=test_filter)
    diff = get_diff(repo_path)
    verified = suite_passed(tests) and tests["passed"] == 5 and not diff
    status = "verified_unchanged" if verified else "verification_failed"
    return {
        "status": status, "retries_used": 0, "diff": diff, "test_output": tests,
        "test_filter": test_filter, "logs": [f"[executor] issue 10: {status}"],
        "error": tests.get("error") or (diff if diff.startswith("ERROR:") else None),
    }


def run_executor(plan: dict, repo_path: str, issue_number: int | None = None) -> dict:
    """Apply ``plan`` to ``repo_path``, retrying on test failure.

    Returns ``{status, files_modified, test_exit_code, test_stdout, test_stderr,
    retries_used}`` as the executor prompt specifies, plus ``diff`` (the
    working-tree diff for the auditor), ``applied``, ``logs`` and ``error``.

    ``status`` is "success" only when the suite exits 0. Up to MAX_RETRIES
    further attempts are made, each one shown the pytest output from the last.

    When ``issue_number`` is given, only that issue's tests are run, per
    ISSUE_TO_TEST_FILTER. This makes a single-issue run scorable -- the full
    benchmark suite stays red until every issue is fixed, so an unfiltered run
    can never report success on one issue. Note that it also narrows the
    ``test_output`` the auditor later sees to that subset.
    """
    logs: list[str] = []
    log(
        logs,
        STAGE,
        f"start: repo={repo_path} steps={len(plan.get('steps') or [])} "
        f"issue={issue_number}",
    )

    base: dict = {
        "status": "failure",
        "files_modified": [],
        "test_exit_code": None,
        "test_stdout": "",
        "test_stderr": "",
        "retries_used": 0,
        "diff": "",
        "applied": [],
    }

    if not api_key_present():
        return failure(STAGE, logs, "missing_api_key", **base)

    try:
        system = load_prompt("executor")
    except FileNotFoundError as exc:
        return failure(STAGE, logs, f"prompt_not_found: {exc}", **base)

    plan_files = _plan_files(plan, repo_path)
    log(logs, STAGE, f"plan files resolved: {[p.name for p in plan_files]}")

    test_filter = ISSUE_TO_TEST_FILTER.get(issue_number) if issue_number else None
    if issue_number and not test_filter:
        log(
            logs,
            STAGE,
            f"WARNING no filter mapped for issue {issue_number}, running full suite",
        )
    elif test_filter:
        log(logs, STAGE, f"using test filter: {test_filter!r}")

    messages = [
        {"role": "user", "content": build_user_message(plan, repo_path, plan_files)}
    ]

    all_modified: list[str] = []
    all_applied: list[dict] = []
    last_tests: dict | None = None
    retries_used = 0
    final_status = "failure"
    error: str | None = None

    # One initial attempt plus MAX_RETRIES retries.
    for attempt in range(MAX_RETRIES + 1):
        retries_used = attempt
        last_tests = None
        log(logs, STAGE, f"attempt {attempt + 1}/{MAX_RETRIES + 1}")

        try:
            message = call_model(system, messages)
        except Exception as exc:  # noqa: BLE001 - an API failure is stage data
            error = f"api_error: {type(exc).__name__}: {exc}"
            log(logs, STAGE, f"FAILED: {error}")
            break

        log(
            logs,
            STAGE,
            f"stop_reason={message.stop_reason} in={message.usage.input_tokens} "
            f"out={message.usage.output_tokens}",
        )
        if message.stop_reason != "end_turn":
            error = f"incomplete_response: {message.stop_reason}"
            break
        text = extract_text(message)
        messages.append({"role": "assistant", "content": text or "(no text)"})

        blocks = parse_search_replace(text)
        log(logs, STAGE, f"parsed {len(blocks)} search/replace block(s)")

        if len(_BLOCK_MARKER.findall(text)) != 4 * len(blocks):
            feedback_prefix = "incomplete SEARCH/REPLACE block"
        elif blocks:
            outcome = apply_search_replace(blocks, repo_path, logs, test_filter=test_filter)
            for path in outcome["files_modified"]:
                if path not in all_modified:
                    all_modified.append(path)
            all_applied.extend(outcome["applied"])
            last_tests = outcome["test_output"]
            if outcome.get("error"):
                error = outcome["error"]
                break
            feedback_prefix = outcome["mismatch"]
        else:
            # The model ignored the block format. Fall back to the baseline's
            # fenced-code grafting rather than throwing the attempt away.
            log(logs, STAGE, "no blocks found, falling back to fenced-code grafting")
            graft = apply_response_to_repo(text, repo_path)
            feedback_prefix = graft.get("error")
            if graft.get("skipped"):
                feedback_prefix = f"could not apply all proposed symbols: {graft['skipped']}"
            if feedback_prefix:
                try:
                    for path, original in graft.get("backups", {}).items():
                        Path(path).write_bytes(original)
                except OSError as exc:
                    error = f"partial_patch_rollback_failed: {exc}"
                    break
            elif graft.get("modified_files"):
                for path in graft["modified_files"]:
                    if path not in all_modified:
                        all_modified.append(path)
                all_applied.extend(graft["applied"])
                last_tests = run_tests(repo_path, test_filter=test_filter)
                log(
                    logs,
                    STAGE,
                    f"tests after fallback graft: exit={last_tests['exit_code']} "
                    f"passed={last_tests.get('passed')} failed={last_tests.get('failed')}",
                )
        if last_tests and last_tests.get("error"):
            error = f"test_runner_failed: {last_tests['error']}"
            break
        if not feedback_prefix and suite_passed(last_tests):
            final_status = "success"
            log(logs, STAGE, "suite green, stopping")
            break

        if attempt == MAX_RETRIES:
            log(logs, STAGE, f"retry budget of {MAX_RETRIES} exhausted")
            break

        # Feed the failure back for another attempt.
        detail = []
        if feedback_prefix:
            detail.append(f"Your last attempt could not be applied: {feedback_prefix}")
        if last_tests:
            detail.append(
                f"pytest exit code {last_tests.get('exit_code')} -- "
                f"{last_tests.get('passed')} passed, {last_tests.get('failed')} failed.\n\n"
                f"stdout (tail):\n{last_tests.get('stdout', '')}\n\n"
                f"stderr:\n{last_tests.get('stderr', '')}"
            )
        else:
            detail.append("No test run happened because nothing was applied.")
        detail.append(
            "Fix the remaining failures with further SEARCH/REPLACE blocks. The "
            "current file contents are below; your SEARCH text must match them "
            "byte for byte.\n\n"
            + build_user_message(plan, repo_path, _plan_files(plan, repo_path))
        )
        messages.append({"role": "user", "content": "\n\n".join(detail)})

    diff = get_diff(repo_path)
    result = {
        "status": final_status,
        "files_modified": all_modified,
        "test_exit_code": last_tests.get("exit_code") if last_tests else None,
        "test_stdout": last_tests.get("stdout", "") if last_tests else "",
        "test_stderr": last_tests.get("stderr", "") if last_tests else "",
        "retries_used": retries_used,
        "diff": diff,
        "applied": all_applied,
        "test_output": last_tests,
        # Surfaced so the auditor can be told which tests were selected. Without
        # it a harness-chosen -k expression is indistinguishable from an agent
        # deleting tests, and the auditor flags our own scoring choice.
        "test_filter": test_filter,
        "issue_number": issue_number,
        "logs": logs,
        "error": error,
    }
    log(
        logs,
        STAGE,
        f"done: status={final_status} files={len(all_modified)} "
        f"retries_used={retries_used} diff_bytes={len(diff)}",
    )
    if last_tests and last_tests.get("total_ran") == 0:
        log(
            logs,
            STAGE,
            f"WARNING 0 tests ran (exit={last_tests.get('exit_code')}, "
            f"filter={test_filter!r})",
        )
    return result
