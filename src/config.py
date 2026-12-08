"""Central configuration for the micro1 SWE auditor.

Holds the model id, retry budget, and the loader for the XML stage prompts
in src/prompts/.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parent
load_dotenv(REPO_ROOT / ".env", override=False)

# Model used by every stage (investigator, planner, executor, auditor) and by
# the single-prompt baseline, so the comparison isolates scaffolding, not model.
MODEL = os.environ.get("ANTHROPIC_MODEL", "").strip() or "claude-opus-5"

# How many times the executor may retry a fix after a failing test run before
# giving up and reporting to the human.
MAX_RETRIES = 3

# Where the four XML stage prompts live.
PROMPTS_DIR = SRC_DIR / "prompts"

# Benchmark repo the agent is pointed at.
BENCHMARK_DIR = REPO_ROOT / "benchmark"


def load_prompt(name: str) -> str:
    """Read a stage prompt from PROMPTS_DIR and return its raw XML text.

    Accepts either a bare stage name ("auditor") or a filename
    ("auditor.xml"). Raises FileNotFoundError listing the available prompts
    when the name does not resolve, since a missing stage prompt is a
    programming error, not a runtime condition to recover from.
    """
    filename = name if name.endswith(".xml") else f"{name}.xml"
    path = PROMPTS_DIR / filename

    if not path.is_file():
        available = sorted(p.stem for p in PROMPTS_DIR.glob("*.xml"))
        raise FileNotFoundError(
            f"No prompt {filename!r} in {PROMPTS_DIR}. Available: {available}"
        )

    return path.read_text(encoding="utf-8")
