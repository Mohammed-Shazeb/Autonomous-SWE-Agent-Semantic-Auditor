"""Investigator stage: locate the bug, read only what is needed, report.

The one stage with tools. It gets the four read-only inspection functions from
tools/repo_tools.py, plus run_tests from tools/test_tools.py for reproducing a
failure, and a hard budget of five calls, matching the constraint in
prompts/investigator.xml -- the budget is the point, since an investigator that
can read the whole repo is not demonstrating investigation.

run_tests executes the suite but changes no code, so the stage stays read-only
with respect to the repository.

``repo_path`` is bound here rather than exposed as a tool parameter, and every
model-supplied path is resolved against it and rejected if it escapes. The
model therefore cannot be talked into grepping outside the benchmark, and
cannot get the path wrong.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import load_prompt  # noqa: E402
from tools.repo_tools import (  # noqa: E402
    grep_search,
    list_directory,
    read_file_range,
    view_symbol_outline,
)
from tools.test_tools import run_tests  # noqa: E402

from .common import (  # noqa: E402
    api_key_present,
    call_model,
    extract_text,
    failure,
    log,
)
from .contracts import Investigation, parse_stage_response

STAGE = "investigator"

# prompts/investigator.xml says "Stop after 5 tool calls maximum".
MAX_TOOL_CALLS = 5

# Guard against a model that never stops asking; a few spare turns on top of
# the tool budget is enough for the nudge-and-finalise exchange.
MAX_TURNS = MAX_TOOL_CALLS + 4

# Ceiling on one serialised tool result, so a wide grep cannot crowd out the
# reasoning budget of the turn that reads it.
#
# Sized to fit a run_tests result whole: test_tools caps stdout and stderr at
# 2000 chars each, and JSON escaping of newlines and quotes roughly doubles a
# traceback. Truncating that mid-string would hand the model a corrupted stack
# trace, which is the one thing it called the tool to read.
MAX_TOOL_RESULT_CHARS = 10000

TOOL_SCHEMAS = [
    {
        "name": "grep_search",
        "description": (
            "Regex-search the repository for a pattern. Use it to locate "
            "function names, class names, or error messages. Returns matches as "
            "{file, line, text}. The repository root is fixed; do not pass a path."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Python regular expression to search for.",
                }
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "read_file_range",
        "description": (
            "Read an inclusive, 1-indexed line range of one file. Returns the "
            "lines prefixed with their numbers so you can cite exact locations. "
            "Read 30-60 lines at a time, never a whole file."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "file_path": {
                    "type": "string",
                    "description": "Path to the file, relative to the repository root.",
                },
                "start_line": {"type": "integer", "description": "First line to read."},
                "end_line": {"type": "integer", "description": "Last line to read."},
            },
            "required": ["file_path", "start_line", "end_line"],
            "additionalProperties": False,
        },
    },
    {
        "name": "list_directory",
        "description": (
            "List the immediate children of a directory. Directories carry a "
            "trailing slash. Use '.' for the repository root."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Directory relative to the repository root; '.' for the root.",
                }
            },
            "required": ["path"],
            "additionalProperties": False,
        },
    },
    {
        "name": "view_symbol_outline",
        "description": (
            "Extract the class and function outline of a Python file with line "
            "numbers. Cheaper than reading the file; use it to find where a "
            "symbol is defined before reading around it."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "file_path": {
                    "type": "string",
                    "description": "Python file relative to the repository root.",
                }
            },
            "required": ["file_path"],
            "additionalProperties": False,
        },
    },
    {
        "name": "run_tests",
        "description": (
            "Run the repository's pytest suite to reproduce the reported failure "
            "and see the stack trace. Returns {exit_code, stdout, stderr, error}: "
            "exit_code 0 means everything passed, 1 means tests failed, 5 means "
            "no tests were collected. stdout is the tail of the pytest output and "
            "stderr is pruned to error-bearing lines. Takes no arguments -- the "
            "repository is fixed. Use this to observe what is broken; you are not "
            "here to fix it."
        ),
        "input_schema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
]


def _resolve_inside(repo_path: str, candidate: str) -> Path | None:
    """Resolve ``candidate`` against ``repo_path``, or None if it escapes.

    Returning None rather than raising keeps a bad path a tool-level error the
    model can react to and retry, which is what the prompt tells it to do.
    """
    try:
        root = Path(repo_path).resolve()
        target = (root / candidate).resolve()
        target.relative_to(root)
    except (ValueError, OSError, RuntimeError):
        return None
    return target


def dispatch_tool(name: str, tool_input: dict, repo_path: str) -> dict:
    """Execute one tool call and return its dict result.

    Never raises: an unknown tool or a path outside the repo comes back as an
    ``error`` field, the same shape repo_tools already uses.
    """
    schema = next((tool["input_schema"] for tool in TOOL_SCHEMAS if tool["name"] == name), None)
    if schema is None:
        return {"error": "unknown_tool", "detail": f"no tool named {name!r}"}
    required = schema.get("required", [])
    if not isinstance(tool_input, dict) or set(tool_input) != set(required):
        return {"error": "invalid_arguments", "detail": f"expected fields {required}"}
    for field, description in schema["properties"].items():
        expected = str if description["type"] == "string" else int
        if type(tool_input[field]) is not expected:
            return {"error": "invalid_arguments", "detail": f"invalid type for {field}"}
        if expected is str and "\x00" in tool_input[field]:
            return {"error": "invalid_arguments", "detail": f"null byte in {field}"}

    if name == "grep_search":
        return grep_search(tool_input.get("query", ""), repo_path)

    if name == "list_directory":
        target = _resolve_inside(repo_path, tool_input.get("path", "."))
        if target is None:
            return {"files": [], "error": "permission_denied",
                    "detail": "path is outside the repository"}
        return list_directory(str(target))

    if name == "read_file_range":
        target = _resolve_inside(repo_path, tool_input.get("file_path", ""))
        if target is None:
            return {"content": "", "error": "file_not_found",
                    "detail": "path is outside the repository"}
        return read_file_range(
            str(target),
            int(tool_input.get("start_line", 1)),
            int(tool_input.get("end_line", 1)),
        )

    if name == "view_symbol_outline":
        target = _resolve_inside(repo_path, tool_input.get("file_path", ""))
        if target is None:
            return {"symbols": [], "error": "file_not_found",
                    "detail": "path is outside the repository"}
        return view_symbol_outline(str(target))

    if name == "run_tests":
        # repo_path is bound here, not model-supplied, so the investigator
        # cannot point the suite at anything outside the benchmark.
        outcome = run_tests(repo_path)
        # Narrowed to the four keys the schema advertises, plus the pass/fail
        # counts, which are what makes "no tests collected" legible rather than
        # looking like a clean run.
        result = {
            "exit_code": outcome.get("exit_code"),
            "stdout": outcome.get("stdout", ""),
            "stderr": outcome.get("stderr", ""),
            "error": outcome.get("error"),
        }
        for key in ("passed", "failed", "errors", "skipped", "total_ran"):
            if key in outcome:
                result[key] = outcome[key]
        return result

    raise AssertionError(f"tool schema missing an implementation: {name}")


def build_user_message(issue_text: str, repo_path: str) -> str:
    """The investigator's only input: the issue and where to look."""
    return (
        "Investigate this issue and produce your investigation report JSON.\n\n"
        "=== ISSUE ===\n"
        f"{issue_text}\n\n"
        "=== REPOSITORY ===\n"
        f"All tool paths are relative to the repository root: {repo_path}\n"
        f"Start with list_directory('.') if you need to orient yourself.\n\n"
        f"You have at most {MAX_TOOL_CALLS} tool calls. Spend them, then output "
        "the JSON report."
    )


def run_investigator(issue_text: str, repo_path: str) -> dict:
    """Investigate ``issue_text`` in ``repo_path`` and return the report.

    Returns the investigation_report JSON at the top level, plus ``logs`` (the
    full tool-call trajectory) and ``error`` (None on success). On a parse
    failure the raw reply is preserved under ``raw_response`` so a malformed
    stage can be diagnosed after the fact rather than re-run.
    """
    logs: list[str] = []
    if not issue_text.strip():
        return failure(STAGE, logs, "empty_issue")
    log(logs, STAGE, f"start: repo={repo_path}, issue={issue_text.splitlines()[0][:80]!r}")

    if not api_key_present():
        return failure(STAGE, logs, "missing_api_key")

    try:
        system = load_prompt("investigator")
    except FileNotFoundError as exc:
        return failure(STAGE, logs, f"prompt_not_found: {exc}")

    messages: list[dict] = [
        {"role": "user", "content": build_user_message(issue_text, repo_path)}
    ]
    tool_calls_used = 0
    nudged = False

    for turn in range(MAX_TURNS):
        try:
            message = call_model(system, messages, tools=TOOL_SCHEMAS)
        except Exception as exc:  # noqa: BLE001 - an API failure is stage data
            return failure(STAGE, logs, f"api_error: {type(exc).__name__}: {exc}")

        log(
            logs,
            STAGE,
            f"turn {turn + 1}: stop_reason={message.stop_reason} "
            f"in={message.usage.input_tokens} out={message.usage.output_tokens}",
        )
        messages.append({"role": "assistant", "content": message.content})

        if message.stop_reason != "tool_use":
            if message.stop_reason != "end_turn":
                return failure(STAGE, logs, f"incomplete_response: {message.stop_reason}")
            text = extract_text(message)
            report, parse_error = parse_stage_response(text, Investigation)
            if parse_error:
                result = failure(STAGE, logs, f"parse_error: {parse_error}")
                result["raw_response"] = text
                return result
            log(
                logs,
                STAGE,
                f"report: scope={report.get('scope')} confidence={report.get('confidence')} "
                f"files={report.get('affected_files')}",
            )
            report["logs"] = logs
            report["error"] = None
            report["tool_calls_used"] = tool_calls_used
            return report

        tool_results = []
        for block in message.content:
            if getattr(block, "type", None) != "tool_use":
                continue

            if tool_calls_used >= MAX_TOOL_CALLS:
                # Budget spent. Answer the call with an error rather than
                # silently executing it, so the model is told to finalise.
                log(logs, STAGE, f"refused {block.name}: tool budget exhausted")
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "is_error": True,
                    "content": (
                        f"Tool budget of {MAX_TOOL_CALLS} calls is exhausted. "
                        "Output your investigation report JSON now."
                    ),
                })
                continue

            tool_input = block.input if isinstance(block.input, dict) else {}
            output = dispatch_tool(block.name, tool_input, repo_path)
            tool_calls_used += 1
            serialised = json.dumps(output, default=str)[:MAX_TOOL_RESULT_CHARS]
            log(
                logs,
                STAGE,
                f"tool {tool_calls_used}/{MAX_TOOL_CALLS} {block.name}({json.dumps(tool_input)[:120]}) "
                f"-> error={output.get('error')} {len(serialised)}b",
            )
            tool_results.append({
                "type": "tool_result",
                "tool_use_id": block.id,
                "content": serialised,
            })

        messages.append({"role": "user", "content": tool_results})

        if tool_calls_used >= MAX_TOOL_CALLS and not nudged:
            messages.append({
                "role": "user",
                "content": (
                    "You have used your full tool budget. Output the "
                    "investigation report JSON now, with no further tool calls."
                ),
            })
            nudged = True
            log(logs, STAGE, "budget exhausted, asked for final JSON")

    return failure(STAGE, logs, f"no_final_json_after_{MAX_TURNS}_turns")
