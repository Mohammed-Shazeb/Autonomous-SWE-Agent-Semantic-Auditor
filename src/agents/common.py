"""Shared plumbing for the four agent stages.

Each stage needs the same four things: an XML system prompt, one Anthropic
call against the model in config.py, a tolerant JSON parse of the reply, and a
trajectory log. Rather than triplicate that, it lives here.

Return-shape convention for every stage: the stage's own JSON at the top level,
plus ``logs`` (list of trajectory strings) and ``error`` (None or a short
code). The orchestrator strips the last two with ``strip_meta`` before handing
a report to the next stage, so a downstream prompt never sees the log noise.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

# Agents live in src/agents/; config.py and tools/ live in src/.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import MODEL  # noqa: E402

# Generous enough for a plan or a set of search/replace blocks, in line with
# baseline.py so the staged pipeline and the control use the same ceiling.
MAX_TOKENS = 8000

# Keys that are transport, not stage output.
_META_KEYS = ("logs", "error", "raw_response")


def api_key_present() -> bool:
    """Whether an API key is visible in the environment.

    Checked before building a client so a missing key becomes a stage result
    the orchestrator can report, rather than an exception mid-graph.
    """
    return bool(os.environ.get("ANTHROPIC_API_KEY"))


def get_client():
    """Construct an Anthropic client lazily.

    Deliberately not built at import time: ``src/orchestrator.py`` is meant to
    be importable (and its graph compilable) on a machine with no API key.
    """
    from anthropic import Anthropic

    return Anthropic()


def log(logs: list, stage: str, message: str) -> None:
    """Append one trajectory line, stage-tagged so a merged log stays readable."""
    logs.append(f"[{stage}] {message}")


def call_model(
    system: str,
    messages: list,
    tools: list | None = None,
    max_tokens: int = MAX_TOKENS,
):
    """One Messages API call against the configured model.

    ``thinking`` is deliberately not passed: on claude-opus-5 adaptive thinking
    is already the default, and omitting it keeps every stage identical to
    baseline.py so the comparison isolates scaffolding rather than sampling
    settings.
    """
    client = get_client()
    kwargs: dict = {
        "model": MODEL,
        "max_tokens": max_tokens,
        "system": system,
        "messages": messages,
    }
    if tools:
        kwargs["tools"] = tools
    return client.messages.create(**kwargs)


def extract_text(message) -> str:
    """Concatenate the text blocks of a response, ignoring thinking/tool blocks."""
    return "".join(
        block.text for block in message.content if getattr(block, "type", None) == "text"
    )


def _extract_json_object(text: str) -> str | None:
    """Return the first complete ``{...}`` object in ``text``, or None.

    Brace-matched rather than regex-matched, and string-aware, so a brace
    inside a JSON string value cannot end the object early. This also means a
    fenced ```json block needs no special handling: the fence sits outside the
    braces.
    """
    start = text.find("{")
    if start == -1:
        return None

    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start:index + 1]
    return None


def parse_json_response(text: str) -> tuple[dict | None, str | None]:
    """Parse the JSON a stage was asked to emit. Returns ``(parsed, error)``.

    The prompts all say "output ONLY valid JSON", but a stage that adds a
    sentence of preamble anyway should degrade to a reported parse failure, not
    a crashed graph -- so the object is located inside whatever prose arrived.
    """
    if not text or not text.strip():
        return None, "empty_response"

    candidate = _extract_json_object(text)
    if candidate is None:
        return None, "no_json_object_found"

    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError as exc:
        return None, f"json_decode_error: {exc}"

    if not isinstance(parsed, dict):
        return None, "json_not_an_object"
    return parsed, None


def strip_meta(result: dict) -> dict:
    """Drop the transport keys, leaving just the stage's own JSON.

    Used by the orchestrator before passing a report into the next stage's
    prompt: the planner should see the investigation report, not the
    investigator's tool-call log.
    """
    return {key: value for key, value in result.items() if key not in _META_KEYS}


def failure(stage: str, logs: list, error: str, **extra) -> dict:
    """Build a uniform failure result for a stage that could not complete."""
    log(logs, stage, f"FAILED: {error}")
    result = {"logs": logs, "error": error}
    result.update(extra)
    return result
