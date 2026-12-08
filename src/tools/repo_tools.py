"""Read-only repository inspection tools for the agent stages.

Every function returns a dict with an ``error`` key and never raises. The
agent stages branch on ``error``, so a raw exception escaping a tool would
crash the graph instead of giving the model something to react to.
"""

from __future__ import annotations

import ast
import multiprocessing
import os
import re
import time
from pathlib import Path

# Directories never worth searching: dependencies, VCS internals, caches.
SKIP_DIRS = {
    ".git",
    "venv",
    ".venv",
    "env",
    "__pycache__",
    ".pytest_cache",
    "node_modules",
    ".mypy_cache",
    ".ruff_cache",
    "build",
    "dist",
    ".idea",
    ".vscode",
    "runs",
}

# Extensions treated as source text. Anything else is skipped as binary-ish.
TEXT_SUFFIXES = {
    ".py", ".pyi", ".txt", ".md", ".rst", ".xml", ".json", ".yaml", ".yml",
    ".toml", ".ini", ".cfg", ".js", ".ts", ".jsx", ".tsx", ".html", ".css",
    ".sh", ".bat", ".sql", "",
}

# Guardrails so one tool call cannot flood the model's context.
GREP_TIMEOUT_SECONDS = 10.0
MAX_MATCHES = 100
MAX_LINE_LENGTH = 300
MAX_FILE_BYTES = 2_000_000


def python_sources(repo_path: str) -> list[Path]:
    """Collect editable regular Python files within the benchmark."""
    root = Path(repo_path).resolve()
    files = []
    for directory, subdirs, names in os.walk(root):
        folder = Path(directory)
        subdirs[:] = sorted(d for d in subdirs if d not in SKIP_DIRS and not d.startswith(".")
                            and not (folder / d).is_symlink()
                            and (folder / d).resolve().is_relative_to(root))
        for name in sorted(names):
            path = folder / name
            if (path.suffix == ".py" and not path.is_symlink() and path.is_file()
                    and path.resolve().is_relative_to(root)):
                files.append(path)
    return files


def grep_search(query: str, repo_path: str) -> dict:
    """Give the entire regex search a deadline, including any single match."""
    context = multiprocessing.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    with receiver, sender:
        process = context.Process(target=_grep_worker, args=(sender, query, repo_path))
        try:
            process.start()
            sender.close()
            if receiver.poll(GREP_TIMEOUT_SECONDS):
                return receiver.recv()
            return {"matches": [], "error": "timeout", "detail": "search deadline exceeded"}
        except (OSError, EOFError, RuntimeError) as exc:
            return {"matches": [], "error": "search_failed", "detail": str(exc)}
        finally:
            if process.pid is not None:
                if process.is_alive():
                    process.terminate()
                process.join()
            process.close()


def _grep_worker(sender, query: str, repo_path: str) -> None:
    with sender:
        sender.send(_scan_files(query, repo_path))


def _scan_files(query: str, repo_path: str) -> dict:
    """Search ``repo_path`` recursively for ``query`` as a regex.

    Returns ``{"matches": [...], "error": None | "timeout" | "not_found"}``.
    Each match is ``{"file", "line", "text"}`` with a repo-relative path.

    ``not_found`` means nothing was found -- either the path does not exist or
    the query had zero hits; ``detail`` distinguishes the two so the model can
    tell "fix your path" from "broaden your query". ``timeout`` means the walk
    exceeded GREP_TIMEOUT_SECONDS and ``matches`` holds a partial result.
    """
    root = Path(repo_path)
    if not root.exists():
        return {"matches": [], "error": "not_found", "detail": f"path does not exist: {repo_path}"}

    try:
        pattern = re.compile(query)
    except re.error as exc:
        # An invalid regex is the model's mistake, so report it as a miss with
        # a detail it can act on rather than crashing the stage.
        return {"matches": [], "error": "not_found", "detail": f"invalid regex {query!r}: {exc}"}

    deadline = time.monotonic() + GREP_TIMEOUT_SECONDS
    matches: list[dict] = []
    timed_out = False

    if root.is_file():
        candidates = [root]
        walk_root = root.parent
    else:
        candidates = None
        walk_root = root

    def scan(path: Path) -> bool:
        """Scan one file. Returns False if the deadline passed mid-scan."""
        try:
            if (path.is_symlink() or not path.resolve().is_relative_to(walk_root.resolve())
                    or not path.is_file() or path.stat().st_size > MAX_FILE_BYTES):
                return True
            with path.open("r", encoding="utf-8", errors="replace") as handle:
                for lineno, line in enumerate(handle, start=1):
                    if lineno % 500 == 0 and time.monotonic() > deadline:
                        return False
                    if pattern.search(line):
                        try:
                            rel = str(path.relative_to(walk_root))
                        except ValueError:
                            rel = str(path)
                        matches.append({
                            "file": rel.replace("\\", "/"),
                            "line": lineno,
                            "text": line.rstrip("\n")[:MAX_LINE_LENGTH],
                        })
                        if len(matches) >= MAX_MATCHES:
                            return False
        except (OSError, UnicodeError):
            # Unreadable file: skip it, the search as a whole still succeeds.
            pass
        return True

    if candidates is not None:
        if not scan(candidates[0]):
            timed_out = time.monotonic() > deadline
    else:
        for dirpath, dirnames, filenames in os.walk(walk_root):
            dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not d.startswith(".")]
            if time.monotonic() > deadline:
                timed_out = True
                break
            for filename in filenames:
                candidate = Path(dirpath) / filename
                if candidate.suffix.lower() not in TEXT_SUFFIXES:
                    continue
                if not scan(candidate):
                    timed_out = time.monotonic() > deadline
                    break
            if timed_out or len(matches) >= MAX_MATCHES:
                break

    if timed_out:
        return {"matches": matches, "error": "timeout",
                "detail": f"exceeded {GREP_TIMEOUT_SECONDS}s, partial results"}
    if not matches:
        return {"matches": [], "error": "not_found", "detail": f"no lines match {query!r}"}
    return {"matches": matches, "error": None, "truncated": len(matches) >= MAX_MATCHES}


def read_file_range(file_path: str, start_line: int, end_line: int) -> dict:
    """Read lines ``start_line``..``end_line`` inclusive, 1-indexed.

    Returns ``{"content": str, "error": None | "file_not_found"}``. Content
    lines are prefixed with their line number so the model can cite exact
    locations, which the investigator prompt requires. Out-of-range bounds are
    clamped rather than treated as errors.
    """
    path = Path(file_path)
    if not path.is_file():
        return {"content": "", "error": "file_not_found",
                "detail": f"not a readable file: {file_path}"}

    try:
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            all_lines = handle.readlines()
    except OSError as exc:
        return {"content": "", "error": "file_not_found", "detail": str(exc)}

    total = len(all_lines)
    start = max(1, int(start_line))
    end = min(total, int(end_line))
    if start > total:
        return {"content": "", "error": None, "total_lines": total,
                "detail": f"start_line {start} is past end of file ({total} lines)"}

    numbered = [f"{n}: {all_lines[n - 1].rstrip(chr(10))}" for n in range(start, end + 1)]
    return {
        "content": "\n".join(numbered),
        "error": None,
        "start_line": start,
        "end_line": end,
        "total_lines": total,
    }


def list_directory(path: str) -> dict:
    """List the immediate children of ``path``.

    Returns ``{"files": [...], "error": None | "permission_denied"}``.
    Directories carry a trailing ``/`` so the model can navigate without a
    second call. A missing path is reported via ``detail`` with an empty list.
    """
    target = Path(path)
    if not target.exists():
        return {"files": [], "error": None, "detail": f"path does not exist: {path}"}
    if not target.is_dir():
        return {"files": [], "error": None, "detail": f"not a directory: {path}"}

    try:
        entries = sorted(target.iterdir(), key=lambda p: (p.is_file(), p.name.lower()))
    except PermissionError as exc:
        return {"files": [], "error": "permission_denied", "detail": str(exc)}
    except OSError as exc:
        return {"files": [], "error": "permission_denied", "detail": str(exc)}

    files = []
    for entry in entries:
        try:
            files.append(f"{entry.name}/" if entry.is_dir() else entry.name)
        except OSError:
            files.append(entry.name)
    return {"files": files, "error": None, "path": str(target)}


def view_symbol_outline(file_path: str) -> dict:
    """Extract the class and function outline of a Python file via ``ast``.

    Returns ``{"symbols": [...], "error": None | "parse_error" | "file_not_found"}``.
    Each symbol is ``{"type", "name", "line", "end_line"}``; methods are named
    ``Class.method`` so the model can grep for them directly.

    ``file_not_found`` is returned for a missing file rather than mislabelling
    it ``parse_error``, so the model knows to fix the path, not the syntax.
    """
    path = Path(file_path)
    if not path.is_file():
        return {"symbols": [], "error": "file_not_found",
                "detail": f"not a readable file: {file_path}"}

    try:
        source = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return {"symbols": [], "error": "file_not_found", "detail": str(exc)}

    try:
        tree = ast.parse(source, filename=str(path))
    except SyntaxError as exc:
        return {"symbols": [], "error": "parse_error",
                "detail": f"line {exc.lineno}: {exc.msg}"}
    except (ValueError, RecursionError) as exc:
        # Null bytes or pathological nesting also fail to parse.
        return {"symbols": [], "error": "parse_error", "detail": str(exc)}

    symbols: list[dict] = []

    def walk(node: ast.AST, prefix: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                symbols.append({
                    "type": "class",
                    "name": f"{prefix}{child.name}",
                    "line": child.lineno,
                    "end_line": getattr(child, "end_lineno", child.lineno),
                })
                walk(child, f"{prefix}{child.name}.")
            elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                symbols.append({
                    "type": "method" if prefix else "function",
                    "name": f"{prefix}{child.name}",
                    "line": child.lineno,
                    "end_line": getattr(child, "end_lineno", child.lineno),
                    "args": [a.arg for a in child.args.args],
                })
                walk(child, f"{prefix}{child.name}.")

    walk(tree, "")
    symbols.sort(key=lambda s: s["line"])
    return {"symbols": symbols, "error": None, "total_lines": source.count("\n") + 1}
