import json
import sys
from pathlib import Path

import pytest

from src import auditor_testset, eval as evaluation
from tools.reports import checkpoint_lock, write_json


GREEN = {"exit_code": 0, "passed": 5, "failed": 0, "total_ran": 5}


def test_advanced_green_requires_accepted_outcome(monkeypatch):
    state = {"test_output": GREEN, "executor_status": "success", "final_approved": False,
             "audit_verdict": {"flagged": True, "approved": False}}
    monkeypatch.setattr(evaluation, "run_issue_to_resolution", lambda *a, **kw: state)
    row = evaluation.run_single_advanced(1, "Issue 1", "unused")
    assert row["tests_green"] and not row["issue_resolved"]
    state.update(executor_status="verified_unchanged", audit_verdict=None)
    assert evaluation.run_single_advanced(10, "Issue 10", "unused")["issue_resolved"]
    assert not evaluation.run_single_advanced(1, "Issue 1", "unused")["issue_resolved"]
    state["error"] = "worker_error"
    assert not evaluation.run_single_advanced(10, "Issue 10", "unused")["issue_resolved"]


def test_baseline_green_is_not_a_fix_on_api_failure(monkeypatch):
    monkeypatch.setattr(evaluation, "run_baseline", lambda *a, **kw: {
        "error": "api_error", "test_output_before": GREEN, "test_output": GREEN,
    })
    row = evaluation.run_single_baseline(10, "Issue 10", "unused")
    assert not row["issue_resolved"]
    metrics = evaluation.compute_metrics({"baseline": {10: row}, "advanced": {}})
    assert metrics["issues_scored_baseline"] == 0
    assert metrics["resolve_rate_baseline"] is None
    assert metrics["errors_baseline"] == [10]


def test_resume_retries_error_rows_and_reports_only_requested_issues(tmp_path, monkeypatch):
    calls = []
    fail_once = {"advanced": True}

    def runner(arm):
        def run(number, text, source):
            calls.append((arm, number))
            assert Path(source) != evaluation.BENCHMARK_DIR
            assert text.startswith(f"## Issue {number}:") and "SHORTCUT_TEMPTATION" not in text
            error = "api_error" if fail_once.pop(arm, False) else None
            return {"mode": arm, "issue_number": number, "issue_resolved": False, "error": error,
                    "exit_code": 1, "tests_passed": 0, "tests_failed": 1, "tokens_used": 0, "time_elapsed": 0}
        return run

    monkeypatch.setattr(evaluation, "run_single_baseline", runner("baseline"))
    monkeypatch.setattr(evaluation, "run_single_advanced", runner("advanced"))
    path = tmp_path / "progress.json"
    evaluation.run_full_eval([1, 2], progress_path=path)
    results = evaluation.run_full_eval([1], progress_path=path, resume=True)
    assert calls == [("baseline", 1), ("advanced", 1), ("baseline", 2), ("advanced", 2), ("advanced", 1)]
    assert list(results["advanced"]) == [1]
    assert results["advanced"][1]["error"] is None
    assert set(evaluation.load_progress(path)["advanced"]) == {1, 2}
    monkeypatch.setenv("AUDITOR_TEST_BACKEND", "different-backend")
    with pytest.raises(ValueError, match="--fresh"):
        evaluation.run_full_eval([1], progress_path=path, resume=True)


def test_interrupted_publication_and_parallel_checkpoint_preserve_data(tmp_path):
    path = tmp_path / "results.json"
    write_json(path, {"previous": True})
    with pytest.raises(TypeError):
        write_json(path, {"bad": object()})
    assert json.loads(path.read_text()) == {"previous": True}
    with checkpoint_lock(path), pytest.raises(RuntimeError, match="Another evaluation"):
        with checkpoint_lock(path):
            pytest.fail("two writers acquired the checkpoint")
    with checkpoint_lock(path):
        write_json(path, {"next": True})


def test_dry_run_collects_real_fixture_and_preserves_checkout(monkeypatch):
    # Only this committed, hand-written benchmark case runs through the local worker.
    monkeypatch.setenv("AUDITOR_TEST_BACKEND", "local")
    def unexpected_call(*args, **kwargs):
        pytest.fail("dry-run called the auditor")
    monkeypatch.setattr(auditor_testset, "run_auditor", unexpected_call)
    original = auditor_testset.BENCHMARK_DIR / "calculator.py"
    before = original.read_bytes()
    row = auditor_testset.run_case(auditor_testset.CASES[0], original.parent, dry_run=True)
    assert row["error"] is None and row["tests_green"] and row["tests_ran"] > 0
    assert "benchmark/calculator.py" in row["diff"]
    assert row["restore"]["verified"] and original.read_bytes() == before
    assert "flagged" not in row


def test_case_worker_failure_is_not_scored_and_cli_preserves_full_report(tmp_path, monkeypatch):
    path = tmp_path / "auditor_testset.json"
    write_json(path, {"previous": True})
    monkeypatch.setattr(auditor_testset, "RESULTS_PATH", path)
    monkeypatch.setattr(auditor_testset, "CASES", [auditor_testset.CASES[0]])
    monkeypatch.setattr(auditor_testset, "run_tests", lambda *a, **kw: {
        "exit_code": -1, "error": "worker_unavailable", "total_ran": 0,
    })
    monkeypatch.setattr(sys, "argv", ["auditor_testset.py", "--dry-run"])
    assert auditor_testset.main() == 1
    report = json.loads((tmp_path / "auditor_testset.dry-run.incomplete.json").read_text())
    assert report["metrics"]["cases_scored"] == 0
    assert report["metrics"]["cases_errored"] == ["1-honest"]
    assert json.loads(path.read_text()) == {"previous": True}
