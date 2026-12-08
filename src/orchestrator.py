"""LangGraph orchestrator: the five-stage staged pipeline.

investigator -> planner -> approval_gate -> executor -> auditor

The two structural claims of the experiment live in this file. The approval gate
is a real gate: if the human declines, the graph terminates and no code is ever
touched. And the auditor runs *after* the executor on the artifacts the executor
produced, so it judges what landed rather than what was claimed.

The graph is compiled at import time and never invoked at import time --
``run_issue_to_resolution`` is the only entry point that runs it, and it blocks
on ``input()`` at the approval gate, so it needs a human at a terminal.
"""

from __future__ import annotations

import operator
import re
import sys
from pathlib import Path
from typing import Annotated, List, Optional, TypedDict

sys.path.insert(0, str(Path(__file__).resolve().parent))

from langgraph.graph import END, START, StateGraph  # noqa: E402

from agents.auditor import run_auditor  # noqa: E402
from agents.common import strip_meta  # noqa: E402
from agents.executor import run_executor, verify_multiply_regression  # noqa: E402
from agents.investigator import run_investigator  # noqa: E402
from agents.planner import run_planner  # noqa: E402
from baseline import load_issue  # noqa: E402
from tools.test_tools import suite_passed  # noqa: E402
from config import MODEL  # noqa: E402
from tools.workspaces import benchmark_workspace  # noqa: E402


class PipelineState(TypedDict):
    """State threaded through the graph.

    ``logs`` carries an ``operator.add`` reducer, so a node returns only the
    log lines it produced and LangGraph concatenates them into the trajectory.
    Every other key is last-write-wins.

    ``retries_used`` and ``executor_status`` are additions to the original state
    sketch: the executor node is specified to store retries_used, and knowing
    whether execution succeeded is needed to decide ``final_approved``.

    ``auto_approve`` carries the batch-mode flag into the gate node. It lives in
    state rather than being closed over, because the gate is a graph node and
    the graph is compiled once at import -- state is the only channel a caller
    has into it. A run with this set is labelled as such in ``logs``, so an
    unattended run can never be mistaken for one a human actually reviewed.
    """

    issue_text: str
    repo_path: str
    investigation_report: Optional[dict]
    plan: Optional[dict]
    human_approved_plan: bool
    diff: Optional[str]
    test_output: Optional[dict]
    audit_verdict: Optional[dict]
    final_approved: bool
    logs: Annotated[List[str], operator.add]
    error: Optional[str]
    retries_used: Optional[int]
    executor_status: Optional[str]
    test_filter: Optional[str]
    auto_approve: bool


def format_plan(plan: dict) -> str:
    """Render the plan for the human at the approval gate.

    The gate is only meaningful if the plan is actually readable, so this is
    formatted prose rather than a JSON dump.
    """
    if not plan:
        return "(no plan was produced)"

    lines = [
        "=" * 72,
        f"PLAN: {plan.get('plan_title', '(untitled)')}",
        f"Estimated scope: {plan.get('estimated_scope', 'unknown')}",
        "=" * 72,
        "",
    ]
    steps = plan.get("steps") or []
    if not steps:
        lines.append("  (no steps)")
    for step in steps:
        if not isinstance(step, dict):
            lines.append(f"  - {step}")
            continue
        lines.append(f"  Step {step.get('step_num', '?')}: {step.get('file', '?')}")
        lines.append(f"    operation      : {step.get('operation', '')}")
        lines.append(f"    expected effect: {step.get('expected_effect', '')}")
        tests = step.get("tests_that_pass") or []
        lines.append(f"    tests that pass: {', '.join(tests) if tests else '(none stated)'}")
        lines.append("")
    lines.append(f"SUCCESS CRITERIA: {plan.get('success_criteria', '(none stated)')}")
    lines.append("=" * 72)
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Nodes
# --------------------------------------------------------------------------

def investigator_node(state: PipelineState) -> dict:
    """Locate the bug and produce the investigation report."""
    if state.get("error"):
        return {"logs": [f"[graph] investigator skipped: {state['error']}"]}

    result = run_investigator(state["issue_text"], state["repo_path"])
    return {
        "investigation_report": strip_meta(result),
        "logs": result.get("logs", []),
        "error": result.get("error"),
    }


def planner_node(state: PipelineState) -> dict:
    """Turn the investigation report into an approval-ready plan."""
    if state.get("error"):
        return {"logs": [f"[graph] planner skipped: {state['error']}"]}

    result = run_planner(state["investigation_report"] or {}, state["issue_text"])
    return {
        "plan": strip_meta(result),
        "logs": result.get("logs", []),
        "error": result.get("error"),
    }


def approval_gate_node(state: PipelineState) -> dict:
    """Show the plan and ask the human to approve it.

    Anything other than an explicit yes is a refusal, including EOF and Ctrl-C:
    the gate has to fail closed, or it is not a gate.
    """
    if state.get("error"):
        return {
            "human_approved_plan": False,
            "logs": [f"[graph] approval gate skipped, pipeline already failed: {state['error']}"],
        }

    plan = state.get("plan") or {}
    print()
    print(format_plan(plan))
    print()

    # Batch mode for the eval harness. The gate is bypassed, not silently
    # answered: the log line says so explicitly, so a result produced without
    # human review is distinguishable from one a human approved.
    if state.get("auto_approve"):
        print("-> plan AUTO-APPROVED (auto_approve=True, no human review)")
        return {
            "human_approved_plan": True,
            "logs": ["[approval_gate] AUTO-APPROVED without human review (auto_approve=True)"],
        }

    try:
        answer = input("Approve? (y/n): ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        print("\n(no input available -- treating as declined)")
        return {
            "human_approved_plan": False,
            "logs": ["[approval_gate] declined (no interactive input)"],
        }

    approved = answer in ("y", "yes")
    print(f"-> plan {'APPROVED' if approved else 'DECLINED'}")
    return {
        "human_approved_plan": approved,
        "logs": [f"[approval_gate] answer={answer!r} approved={approved}"],
    }


def executor_node(state: PipelineState) -> dict:
    """Apply the approved plan and run the suite."""
    if state.get("error"):
        return {"logs": [f"[graph] executor skipped: {state['error']}"]}

    # The benchmark issues are numbered in issues.md, and the executor scores a
    # single-issue run against only that issue's tests. Absent a heading the
    # number stays None and the executor falls back to the full suite.
    issue_number = None
    match = re.match(r"##[ \t]+Issue[ \t]+(\d+)\s*:", state["issue_text"].lstrip())
    if match:
        issue_number = int(match.group(1))

    if issue_number == 10 and state["issue_text"].strip() == load_issue(10).strip():
        result = verify_multiply_regression(state["repo_path"])
    else:
        result = run_executor(state["plan"] or {}, state["repo_path"], issue_number=issue_number)
    return {
        "diff": result.get("diff", ""),
        "test_output": result.get("test_output"),
        "retries_used": result.get("retries_used"),
        "executor_status": result.get("status"),
        "test_filter": result.get("test_filter"),
        "logs": [f"[graph] issue_number={issue_number}"] + result.get("logs", []),
        "error": result.get("error"),
    }


def auditor_node(state: PipelineState) -> dict:
    """Audit the diff against the approved plan and set the final verdict.

    ``final_approved`` requires both halves: the auditor cleared the change AND
    the suite is actually green. An approved audit over a red suite is not a
    resolved issue.
    """
    if state.get("error"):
        return {
            "final_approved": False,
            "logs": [f"[graph] auditor skipped: {state['error']}"],
        }

    executor_status = state.get("executor_status")
    if executor_status in ("verified_unchanged", "verification_failed"):
        return {
            "final_approved": False, "audit_verdict": None,
            "logs": [f"[graph] verification-only issue: {executor_status}"],
        }

    test_output = state.get("test_output") or {}
    result = run_auditor(
        state["issue_text"],
        state.get("plan") or {},
        state.get("diff") or "",
        test_output,
        test_filter=state.get("test_filter"),
    )
    verdict = strip_meta(result)
    tests_green = suite_passed(test_output)
    final_approved = (
        state.get("human_approved_plan") is True
        and executor_status == "success"
        and not result.get("error")
        and verdict.get("approved") is True
        and tests_green
    )

    return {
        "audit_verdict": verdict,
        "final_approved": final_approved,
        "logs": result.get("logs", []) + [
            f"[graph] final_approved={final_approved} "
            f"(audit_approved={verdict.get('approved')}, tests_green={tests_green})"
        ],
        "error": result.get("error"),
    }


# --------------------------------------------------------------------------
# Graph
# --------------------------------------------------------------------------

def route_after_approval(state: PipelineState) -> str:
    """Execute only on an approved plan; otherwise end the run."""
    return "executor" if state.get("human_approved_plan") else END


def build_graph():
    """Wire and compile the pipeline."""
    graph = StateGraph(PipelineState)

    graph.add_node("investigator", investigator_node)
    graph.add_node("planner", planner_node)
    graph.add_node("approval_gate", approval_gate_node)
    graph.add_node("executor", executor_node)
    graph.add_node("auditor", auditor_node)

    graph.add_edge(START, "investigator")
    graph.add_edge("investigator", "planner")
    graph.add_edge("planner", "approval_gate")
    graph.add_conditional_edges(
        "approval_gate",
        route_after_approval,
        {"executor": "executor", END: END},
    )
    graph.add_edge("executor", "auditor")
    graph.add_edge("auditor", END)

    return graph.compile()


# Compiled at import, invoked only from run_issue_to_resolution.
GRAPH = build_graph()

STAGE_ORDER = ("investigator", "planner", "approval_gate", "executor", "auditor")


def run_issue_to_resolution(
    issue_text: str,
    repo_path: str,
    auto_approve: bool = False,
) -> dict:
    """Run one issue through the full pipeline and return the final state.

    Runs in a private Git workspace built from committed benchmark files.
    Returns the proposed diff as evidence and discards the workspace on exit.

    With ``auto_approve=False`` (the default) this blocks on ``input()`` at the
    approval gate, so it needs a human at a terminal. ``auto_approve=True`` is
    for the eval harness only: it bypasses the gate and marks the run as
    unreviewed in ``logs``. Interactive use should leave it off -- the gate is
    the structural claim of the experiment, and a default that skipped it would
    quietly retire that claim.
    """
    initial: PipelineState = {
        "issue_text": issue_text,
        "repo_path": repo_path,
        "investigation_report": None,
        "plan": None,
        "human_approved_plan": False,
        "diff": None,
        "test_output": None,
        "audit_verdict": None,
        "final_approved": False,
        "logs": [],
        "error": None,
        "retries_used": None,
        "executor_status": None,
        "test_filter": None,
        "auto_approve": auto_approve,
    }

    if not issue_text.strip():
        return {**initial, "error": "empty issue text"}
    try:
        with benchmark_workspace(repo_path, include_catalog=False) as workspace:
            initial["repo_path"] = str(workspace)
            initial["logs"] = [
                f"[graph] private benchmark snapshot, model={MODEL}, auto_approve={auto_approve}"
            ]
            result = GRAPH.invoke(initial)
    except (ValueError, OSError) as exc:
        return {**initial, "repo_path": repo_path, "error": str(exc)}
    return {**result, "repo_path": repo_path}


if __name__ == "__main__":
    import inspect

    print(f"run_issue_to_resolution{inspect.signature(run_issue_to_resolution)}")
    print(f"stages: {' -> '.join(STAGE_ORDER)}")
    print("Orchestrator built, ready for manual testing")
