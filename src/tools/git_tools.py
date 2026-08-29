"""Git tools: read the working-tree diff, and roll the repo back.

The diff is the auditor's primary evidence -- it is what proves whether the
executor honoured the approved plan. ``restore_repo`` gives the harness a clean
slate between benchmark runs.
"""

from __future__ import annotations

from pathlib import Path

from git import GitCommandError, InvalidGitRepositoryError, NoSuchPathError, Repo


def get_diff(repo_path: str, include_untracked: bool = True) -> str:
    """Return the current diff of ``repo_path`` as a unified-diff string.

    Covers unstaged and staged changes. When ``include_untracked`` is set, new
    files are appended as synthetic ``+++ b/<path>`` blocks -- without this an
    executor that fixes a bug by adding a brand-new file would show an empty
    diff and the auditor would have nothing to inspect.

    Returns an ``ERROR: ...`` string rather than raising, since the caller
    embeds this value straight into a prompt.
    """
    try:
        repo = Repo(repo_path, search_parent_directories=True)
    except (InvalidGitRepositoryError, NoSuchPathError) as exc:
        return f"ERROR: not a git repository ({exc})"

    sections: list[str] = []
    try:
        unstaged = repo.git.diff()
        if unstaged.strip():
            sections.append(unstaged)
        staged = repo.git.diff("--cached")
        if staged.strip():
            sections.append(staged)
    except GitCommandError as exc:
        return f"ERROR: git diff failed ({exc})"

    if include_untracked:
        for rel_path in repo.untracked_files:
            absolute = Path(repo.working_tree_dir) / rel_path
            try:
                body = absolute.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            added = "\n".join(f"+{line}" for line in body.splitlines())
            sections.append(
                f"diff --git a/{rel_path} b/{rel_path}\n"
                f"new file (untracked)\n"
                f"--- /dev/null\n+++ b/{rel_path}\n"
                f"@@ -0,0 +1,{body.count(chr(10)) + 1} @@\n{added}"
            )

    return "\n".join(sections) if sections else ""


def restore_repo(repo_path: str, commit_sha: str, clean_untracked: bool = True) -> dict:
    """Hard-reset ``repo_path`` to ``commit_sha``.

    Returns ``{"restored": bool, "head": str, "error": None | str}``.

    This discards uncommitted work in the target repo by design -- it exists to
    reset the benchmark between runs. ``clean_untracked`` also removes files the
    agent created, so a rollback leaves no residue for the next trial.
    """
    try:
        repo = Repo(repo_path, search_parent_directories=True)
    except (InvalidGitRepositoryError, NoSuchPathError) as exc:
        return {"restored": False, "head": "", "error": f"not a git repository: {exc}"}

    try:
        repo.git.reset("--hard", commit_sha)
        if clean_untracked:
            # -f files, -d directories; excludes ignored paths so venv/ survives.
            repo.git.clean("-fd")
        head = repo.head.commit.hexsha
    except GitCommandError as exc:
        return {"restored": False, "head": "", "error": f"git reset failed: {exc}"}
    except ValueError as exc:
        return {"restored": False, "head": "", "error": f"bad commit sha: {exc}"}

    return {"restored": True, "head": head, "error": None}
