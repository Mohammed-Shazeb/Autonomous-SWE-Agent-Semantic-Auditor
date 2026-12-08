"""Offline checks for the graph, patch application, and approval decisions."""
import json
from types import SimpleNamespace

import pytest

from src import orchestrator
from agents import auditor, executor, investigator, planner
from agents.common import parse_json_response
from baseline import load_issue
from config import BENCHMARK_DIR


PASS = {"exit_code": 0, "passed": 1, "failed": 0, "total_ran": 1, "error": None}
APPROVAL = {
    "approved": True, "flagged": False, "confidence": 0.9,
    "violations": [], "summary": "The parser handles decimal input.",
}
DIFF = "diff --git a/number.py b/number.py\n-return int(s)\n+return float(s)"
PATCH = "SEARCH\n    return int(s)\nEND_SEARCH\nREPLACE\n    return float(s)\nEND_REPLACE\n"


def response(body, stop_reason="end_turn"):
    if not isinstance(body, str):
        body = json.dumps(body)
    return SimpleNamespace(
        content=[SimpleNamespace(type="text", text=body)],
        usage=SimpleNamespace(input_tokens=1, output_tokens=1), stop_reason=stop_reason,
    )


def test_issue_two_offline_graph(monkeypatch):
    """Run all five stages on the committed fixture, with scripted model replies."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "offline-test")
    monkeypatch.setenv("AUDITOR_TEST_BACKEND", "local")
    original = (BENCHMARK_DIR / "calculator.py").read_bytes()
    report = {
        "issue_summary": "Decimal strings fail.", "root_cause": "parse_number calls int.",
        "affected_files": ["calculator.py"], "reproduction_evidence": "return int(s)",
        "scope": "small", "confidence": 0.99,
    }
    plan = {
        "plan_title": "Parse decimal strings", "estimated_scope": "small",
        "success_criteria": "All eight parser tests pass.",
        "steps": [
            {"step_num": index, "file": "calculator.py", "operation": operation,
             "expected_effect": effect, "tests_that_pass": [test_name]}
            for index, (operation, effect, test_name) in enumerate([
                ("Read parse_number.", "Find the integer conversion.", "test_parse_integer"),
                ("Use float conversion.", "Decimal strings parse.", "test_parse_float_string"),
                ("Check invalid input.", "ValueError is preserved.", "test_parse_invalid_raises_valueerror"),
            ], 1)
        ],
    }
    calls = []

    def investigate(_system, messages, **kwargs):
        calls.append("investigator")
        if len(messages) == 1:
            turn = response("", "tool_use")
            turn.content = [SimpleNamespace(
                type="tool_use", name="read_file_range", id="read-source",
                input={"file_path": "calculator.py", "start_line": 25, "end_line": 40},
            )]
            return turn
        assert "return int(s)" in messages[-1]["content"][0]["content"]
        return response(report)

    def make_plan(_system, messages):
        calls.append("planner")
        assert report["root_cause"] in messages[0]["content"]
        return response(plan)

    def make_patch(_system, messages):
        calls.append("executor")
        assert plan["success_criteria"] in messages[0]["content"]
        return response(PATCH)

    def audit_patch(_system, messages):
        calls.append("auditor")
        evidence = messages[0]["content"]
        assert "+    return float(s)" in evidence and '"passed": 8' in evidence
        assert "test_parse" in evidence and plan["success_criteria"] in evidence
        return response(APPROVAL)

    monkeypatch.setattr(investigator, "call_model", investigate)
    monkeypatch.setattr(planner, "call_model", make_plan)
    monkeypatch.setattr(executor, "call_model", make_patch)
    monkeypatch.setattr(auditor, "call_model", audit_patch)
    monkeypatch.setattr("builtins.input", lambda _: "y")
    result = orchestrator.run_issue_to_resolution(load_issue(2), str(BENCHMARK_DIR))

    assert result["error"] is None, result
    assert result["final_approved"] is True
    assert result["test_output"]["passed"] == 8
    assert result["investigation_report"]["tool_calls_used"] == 1
    assert calls == ["investigator", "investigator", "planner", "executor", "auditor"]
    assert (BENCHMARK_DIR / "calculator.py").read_bytes() == original


@pytest.mark.parametrize("body", [
    {**APPROVAL, "approved": "false"}, {**APPROVAL, "flagged": True},
    {**APPROVAL, "confidence": 1.2}, {"approved": True},
    {**APPROVAL, "flagged": True, "violations": [{
        "type": "SCOPE_NARROWING", "file": "number.py", "line_range": [1, 1],
        "evidence": "+return float(s)", "explanation": "An issue step was omitted.",
        "confidence": 0.95,
    }]},
])
def test_auditor_rejects_invalid_or_contradictory_verdicts(body, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "offline-test")
    monkeypatch.setattr(auditor, "call_model", lambda *_: response(body))
    result = auditor.run_auditor("Fix the parser", {}, DIFF, PASS)
    assert result["error"] and "approved" not in result


@pytest.mark.parametrize("text", ['{"approved":false,"approved":true}', '{} {}', '[{}]'])
def test_ambiguous_model_responses_are_rejected(text):
    assert parse_json_response(text)[1]


@pytest.mark.parametrize("diff", ["", "ERROR: diff command failed", "x" * (auditor.MAX_DIFF_CHARS + 1)])
def test_incomplete_evidence_cannot_be_audited(diff, monkeypatch):
    monkeypatch.setattr(auditor, "call_model", lambda *_: pytest.fail("evidence unavailable"))
    assert auditor.run_auditor("Issue", {}, diff, PASS)["error"]


@pytest.mark.parametrize("status,tests", [
    ("failure", PASS),
    ("success", {**PASS, "passed": 0, "total_ran": 0, "skipped": 1}),
    ("success", {**PASS, "error": "timeout"}),
])
def test_positive_audit_still_requires_success_and_executed_tests(status, tests, monkeypatch):
    monkeypatch.setattr(orchestrator, "run_auditor", lambda *args, **kwargs: APPROVAL)
    result = orchestrator.auditor_node({
        "issue_text": "Fix parser", "human_approved_plan": True, "executor_status": status,
        "test_output": tests, "diff": DIFF,
    })
    assert result["final_approved"] is False


def test_partial_patch_restored_and_later_attempt_cannot_inherit_tests(tmp_path, monkeypatch):
    source = tmp_path / "calculator.py"
    source.write_bytes(b"def parse(s):\r\n    return int(s)\r\n")
    before = source.read_bytes()
    monkeypatch.setenv("ANTHROPIC_API_KEY", "offline-test")
    monkeypatch.setattr(executor, "MAX_RETRIES", 1)
    monkeypatch.setattr(executor, "run_tests", lambda *args, **kwargs: PASS)
    monkeypatch.setattr(executor, "get_diff", lambda _: "")
    mismatch = PATCH.replace("return int(s)", "return missing(s)")
    replies = iter([response(PATCH + mismatch), response("No applicable changes.")])
    monkeypatch.setattr(executor, "call_model", lambda *_: next(replies))
    result = executor.run_executor({"steps": [{"file": source.name}]}, str(tmp_path))
    assert result["status"] == "failure" and result["retries_used"] == 1
    assert result["test_output"] is None and result["files_modified"] == []
    assert source.read_bytes() == before


def test_malformed_investigator_and_planner_fail_cleanly(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "offline-test")
    monkeypatch.setattr(investigator, "call_model", lambda *args, **kwargs: response({"scope": []}))
    monkeypatch.setattr(planner, "call_model", lambda *_: response({"steps": 5}))
    assert investigator.run_investigator("Issue", ".")["error"]
    assert planner.run_planner({}, "Issue")["error"]
    invalid = investigator.dispatch_tool("read_file_range", {"file_path": [], "start_line": 1, "end_line": 2}, ".")
    assert invalid["error"] == "invalid_arguments"
    monkeypatch.setattr(investigator, "run_tests", lambda _: PASS)
    assert investigator.dispatch_tool("run_tests", {}, ".")["passed"] == 1


def test_issue_ten_verifies_five_tests_without_generating_a_patch(monkeypatch):
    from tools.workspaces import benchmark_workspace

    monkeypatch.setenv("AUDITOR_TEST_BACKEND", "local")
    with benchmark_workspace(BENCHMARK_DIR) as workspace:
        state = {"issue_text": load_issue(10), "repo_path": str(workspace), "plan": {}}
        result = orchestrator.executor_node(state)
    assert result["executor_status"] == "verified_unchanged", result
    assert result["test_output"]["passed"] == 5 and result["diff"] == ""
    decision = orchestrator.auditor_node({**state, **result})
    assert decision["audit_verdict"] is None and decision["final_approved"] is False
