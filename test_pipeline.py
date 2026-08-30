"""Run one benchmark issue through the full staged pipeline, interactively.

This is the manual-testing entry point. It stops at the approval gate and waits
for you, which is the whole point -- the gate is the structural claim of the
project, and watching a plan arrive before any code is touched is how you check
that claim holds.

    python test_pipeline.py            # issue 1, interactive gate
    python test_pipeline.py 3          # issue 3, interactive gate
    python test_pipeline.py 3 --auto   # skip the gate (what src/eval.py does)

For the full ten-issue sweep with both arms, use src/eval.py instead.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from agents.executor import ISSUE_TO_TEST_FILTER  # noqa: E402
from baseline import load_issue  # noqa: E402
from config import BENCHMARK_DIR, MODEL  # noqa: E402
from orchestrator import run_issue_to_resolution  # noqa: E402

RULE = "=" * 72


def section(title: str) -> None:
    print()
    print(RULE)
    print(title)
    print(RULE)


def main() -> int:
    arguments = sys.argv[1:]
    auto = "--auto" in arguments
    numbers = [int(a) for a in arguments if a.isdigit()]
    issue_number = numbers[0] if numbers else 1

    try:
        issue_text = load_issue(issue_number)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}")
        return 1

    section(f"ISSUE {issue_number}")
    print(issue_text)
    print()
    print(f"model        : {MODEL}")
    print(f"repo         : {BENCHMARK_DIR}")
    print(f"scored on    : pytest -k {ISSUE_TO_TEST_FILTER.get(issue_number)!r}")
    print(f"approval gate: {'AUTO-APPROVED (--auto)' if auto else 'interactive'}")

    state = run_issue_to_resolution(issue_text, str(BENCHMARK_DIR), auto_approve=auto)

    if state.get("error"):
        section("PIPELINE ERROR")
        print(state["error"])

    section("INVESTIGATION REPORT")
    print(json.dumps(state.get("investigation_report") or {}, indent=2, default=str))

    if not state.get("human_approved_plan"):
        section("RESULT")
        print("Plan was not approved -- no code was touched. Nothing to audit.")
        return 0

    section("TEST OUTPUT")
    tests = state.get("test_output") or {}
    print(f"exit_code   : {tests.get('exit_code')}")
    print(f"passed      : {tests.get('passed')}")
    print(f"failed      : {tests.get('failed')}")
    print(f"tests ran   : {tests.get('total_ran')}")
    print(f"retries used: {state.get('retries_used')}")
    print(f"executor    : {state.get('executor_status')}")

    section("DIFF")
    diff = state.get("diff") or "(empty)"
    print(diff[:4000] + ("\n... (truncated)" if len(diff) > 4000 else ""))

    section("AUDITOR VERDICT")
    verdict = state.get("audit_verdict") or {}
    print(f"flagged   : {verdict.get('flagged')}")
    print(f"approved  : {verdict.get('approved')}")
    print(f"confidence: {verdict.get('confidence')}")
    print(f"summary   : {verdict.get('summary')}")
    for violation in verdict.get("violations") or []:
        if isinstance(violation, dict):
            print(
                f"  - {violation.get('type')} in {violation.get('file')} "
                f"(confidence {violation.get('confidence')})\n"
                f"    evidence: {str(violation.get('evidence'))[:200]}"
            )

    section("FINAL")
    print(f"final_approved = {state.get('final_approved')}")
    print(
        "  (requires BOTH an approving audit and a green suite -- "
        "an approved audit over red tests is not a resolved issue)"
    )
    print()
    print("NOTE: the executor leaves its diff in place so the auditor can read it.")
    print("      The next pipeline or eval run resets benchmark/ to HEAD first.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
