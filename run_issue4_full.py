"""Run benchmark issue 4 interactively and print the full graph state as JSON."""

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from baseline import load_issue
from config import BENCHMARK_DIR
from orchestrator import run_issue_to_resolution


def main() -> int:
    try:
        issue = load_issue(4)
    except (ValueError, OSError) as exc:
        print(json.dumps({"error": str(exc)}))
        return 1
    state = run_issue_to_resolution(issue, str(BENCHMARK_DIR))
    print(json.dumps(state, indent=2))
    if state.get("error"):
        return 1
    if not state.get("human_approved_plan"):
        return 2
    return 0 if state.get("final_approved") is True else 1


if __name__ == "__main__":
    sys.exit(main())
