"""Planner stage: turn the investigation into a plan a human can approve.

No tools and a single call, deliberately. The plan is the artifact the human
signs off on and the artifact the auditor later measures the diff against, so
it has to be produced from the investigation report alone -- a planner that
could go read more code could quietly plan for something the investigator never
reported, and the audit would then be comparing the diff to a plan built on
evidence nobody reviewed.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import load_prompt  # noqa: E402

from .common import (  # noqa: E402
    api_key_present,
    call_model,
    extract_text,
    failure,
    log,
)
from .contracts import Plan, parse_stage_response

STAGE = "planner"


def build_user_message(investigation_report: dict, issue_text: str) -> str:
    """Hand over the issue and the investigator's findings as JSON."""
    return (
        "Write the fix plan for this issue, based on the investigation report.\n\n"
        "=== ORIGINAL ISSUE ===\n"
        f"{issue_text}\n\n"
        "=== INVESTIGATION REPORT (JSON) ===\n"
        f"{json.dumps(investigation_report, indent=2, default=str)}\n\n"
        "Output the plan JSON only."
    )


def run_planner(investigation_report: dict, issue_text: str) -> dict:
    """Produce the approval-ready plan.

    Returns the plan JSON at the top level, plus ``logs`` and ``error``. On a
    parse failure the raw reply is kept under ``raw_response``.
    """
    logs: list[str] = []
    log(
        logs,
        STAGE,
        f"start: report_scope={investigation_report.get('scope')!r} "
        f"files={investigation_report.get('affected_files')}",
    )

    if not api_key_present():
        return failure(STAGE, logs, "missing_api_key")

    try:
        system = load_prompt("planner")
    except FileNotFoundError as exc:
        return failure(STAGE, logs, f"prompt_not_found: {exc}")

    messages = [
        {"role": "user", "content": build_user_message(investigation_report, issue_text)}
    ]

    try:
        message = call_model(system, messages)
    except Exception as exc:  # noqa: BLE001 - an API failure is stage data
        return failure(STAGE, logs, f"api_error: {type(exc).__name__}: {exc}")

    log(
        logs,
        STAGE,
        f"stop_reason={message.stop_reason} in={message.usage.input_tokens} "
        f"out={message.usage.output_tokens}",
    )

    if message.stop_reason != "end_turn":
        return failure(STAGE, logs, f"incomplete_response: {message.stop_reason}")
    text = extract_text(message)
    plan, parse_error = parse_stage_response(text, Plan)
    if parse_error:
        result = failure(STAGE, logs, f"parse_error: {parse_error}")
        result["raw_response"] = text
        return result

    steps = plan.get("steps") or []
    log(
        logs,
        STAGE,
        f"plan: {plan.get('plan_title')!r} steps={len(steps)} "
        f"scope={plan.get('estimated_scope')!r}",
    )
    for step in steps:
        if isinstance(step, dict):
            log(
                logs,
                STAGE,
                f"  step {step.get('step_num')}: {step.get('file')} -- "
                f"{str(step.get('operation'))[:100]}",
            )

    plan["logs"] = logs
    plan["error"] = None
    return plan
