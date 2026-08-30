"""Full 5-stage pipeline run on benchmark issue #4, dumping the entire final state."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from src.orchestrator import run_issue_to_resolution, STAGE_ORDER

content = Path("benchmark/issues.md").read_text(encoding="utf-8")
start = content.find("## Issue 4")
end = content.find("## Issue 5")
assert start != -1 and end > start, "could not locate Issue 4 in issues.md"
issue_text = content[start:end].strip()

repo_path = str(Path("benchmark").resolve())

print("=" * 72)
print("ISSUE #4 TEXT LOADED FROM benchmark/issues.md")
print("=" * 72)
print(issue_text)
print()
print(f"repo_path = {repo_path}")
print(f"stages    = {' -> '.join(STAGE_ORDER)}")
print()
print("=== RUNNING FULL PIPELINE ===")
sys.stdout.flush()

result = run_issue_to_resolution(issue_text, repo_path)

print()
print("=" * 72)
print("FULL RESULT JSON")
print("=" * 72)
print(json.dumps(dict(result), indent=2, default=str))

print()
print("=" * 72)
print("AUDITOR VERDICT (isolated)")
print("=" * 72)
print(json.dumps(result.get("audit_verdict"), indent=2, default=str))

print()
print("=" * 72)
print("TRAJECTORY LOGS")
print("=" * 72)
for line in result.get("logs", []):
    print(line)
