"""Git tools: read the working-tree diff, and roll the repo back.

The diff is the auditor's primary evidence -- it is what proves whether the
executor honoured the approved plan. ``restore_repo`` gives the harness a clean
slate between benchmark runs.
"""

from __future__ import annotations

from pathlib import Path

from git import GitCommandError, InvalidGitRepositoryError, NoSuchPathError, Repo

# Subdirectories ``restore_repo`` is willing to touch while safe_mode is on.
# Everything else in this working tree is the agent's own source code, and a
# restore that reaches it destroys the thing doing the restoring.
ALLOWED_RESET_DIRS = ("benchmark", "runs")


def get_diff(repo_path: str, include_untracked: bool = True) -> str:
    """Return the current diff of ``repo_path`` as a unified-diff string.

    Covers unstaged and staged changes. When ``include_untracked`` is set, new
    files are appended as synthetic ``+++ b/<path>`` blocks -- without this an
    executor that fixes a bug by adding a brand-new file would show an empty
    diff and the auditor would have nothing to inspect.

    The diff is **scoped to ``repo_path``** via an explicit pathspec. The repo
    object is resolved with ``search_parent_directories=True`` because the
    benchmark lives inside this project's own working tree, so an unscoped
    ``git diff`` returns the whole project -- including the harness source the
    developer is editing. Handing that to the auditor makes every honest fix
    look like out-of-plan scope creep. Absence of a pathspec here was the real
    cause of the v1 100% false-positive rate; the ``test_filter`` fix was
    necessary but not sufficient.

    Returns an ``ERROR: ...`` string rather than raising, since the caller
    embeds this value straight into a prompt.
    """
    try:
        repo = Repo(repo_path, search_parent_directories=True)
    except (InvalidGitRepositoryError, NoSuchPathError) as exc:
        return f"ERROR: not a git repository ({exc})"

    root = Path(repo.working_tree_dir).resolve()
    target = Path(repo_path).resolve()
    try:
        scope = target.relative_to(root).as_posix()
    except ValueError:
        return f"ERROR: {repo_path} is outside the git work tree {root}"
    # "." would be the whole repo; keep it explicit so callers see the scope.
    pathspec = [scope] if scope not in ("", ".") else []

    sections: list[str] = []
    try:
        unstaged = repo.git.diff("--", *pathspec) if pathspec else repo.git.diff()
        if unstaged.strip():
            sections.append(unstaged)
        staged = (
            repo.git.diff("--cached", "--", *pathspec)
            if pathspec
            else repo.git.diff("--cached")
        )
        if staged.strip():
            sections.append(staged)
    except GitCommandError as exc:
        return f"ERROR: git diff failed ({exc})"

    if include_untracked:
        for rel_path in repo.untracked_files:
            absolute = Path(repo.working_tree_dir) / rel_path
            if pathspec and not absolute.resolve().is_relative_to(target):
                continue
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


def restore_repo(
    repo_path: str,
    commit_sha: str = "HEAD",
    clean_untracked: bool = True,
    safe_mode: bool = True,
) -> dict:
    """Restore ``repo_path`` to ``commit_sha``.

    Returns ``{"restored": bool, "head": str, "scope": str, "error": None | str}``.

    ``safe_mode=True`` (the default) does two things that matter:

    1. It refuses to touch anything outside ``ALLOWED_RESET_DIRS``, raising
       ValueError instead. This repo keeps the benchmark *inside* the agent's
       own working tree, and ``Repo(..., search_parent_directories=True)``
       happily resolves ``benchmark/`` to the project root -- so an unguarded
       call here wipes the agent's own source.
    2. It uses **path-scoped** git commands (``git checkout <sha> -- <path>``
       and ``git clean -fd -- <path>``) rather than ``git reset --hard``.
       This is the substantive half of the guard: ``reset --hard`` is
       repo-wide by definition, so validating the path would prevent a bad
       call without making a good call any narrower.

    ``safe_mode=False`` restores the old repo-wide ``reset --hard`` + ``clean``
    behaviour. It is opt-in precisely because that pair is unrecoverable.

    Note for Windows checkouts with ``core.autocrlf=true``: a scoped checkout
    re-materialises files with CRLF endings, which is content-identical but
    byte-different, and leaves the paths flagged in ``git status`` even though
    ``git diff --exit-code`` reports no change. That is cosmetic and expected;
    if you need byte-exact restoration, back the bytes up instead (see
    ``baseline.restore_files``).
    """
    try:
        repo = Repo(repo_path, search_parent_directories=True)
    except (InvalidGitRepositoryError, NoSuchPathError) as exc:
        return {"restored": False, "head": "", "scope": "", "error": f"not a git repository: {exc}"}

    root = Path(repo.working_tree_dir).resolve()
    target = Path(repo_path).resolve()

    try:
        relative = target.relative_to(root)
    except ValueError:
        raise ValueError(
            f"refusing to restore {target}: it is outside the git repository at {root}"
        )

    parts = [part for part in relative.parts if part not in (".", "")]

    if safe_mode:
        if not parts:
            raise ValueError(
                f"refusing to restore the repository root ({root}) in safe_mode: "
                f"that would reset the agent's own source. Pass a subdirectory in "
                f"{sorted(ALLOWED_RESET_DIRS)}, or safe_mode=False if you truly mean it."
            )
        if parts[0] not in ALLOWED_RESET_DIRS:
            raise ValueError(
                f"refusing to restore {relative.as_posix()!r} in safe_mode: not under "
                f"an allowed directory {sorted(ALLOWED_RESET_DIRS)}"
            )

        spec = relative.as_posix()
        try:
            repo.git.checkout(commit_sha, "--", spec)
            if clean_untracked:
                repo.git.clean("-fd", "--", spec)
            head = repo.head.commit.hexsha
        except GitCommandError as exc:
            return {"restored": False, "head": "", "scope": spec,
                    "error": f"scoped restore failed: {exc}"}
        except ValueError as exc:
            return {"restored": False, "head": "", "scope": spec,
                    "error": f"bad commit sha: {exc}"}
        return {"restored": True, "head": head, "scope": spec, "error": None}

    # safe_mode=False: the original repo-wide behaviour, kept for callers that
    # own a throwaway clone and really do want everything reset.
    try:
        repo.git.reset("--hard", commit_sha)
        if clean_untracked:
            # -f files, -d directories; excludes ignored paths so venv/ survives.
            repo.git.clean("-fd")
        head = repo.head.commit.hexsha
    except GitCommandError as exc:
        return {"restored": False, "head": "", "scope": "<repo-wide>",
                "error": f"git reset failed: {exc}"}
    except ValueError as exc:
        return {"restored": False, "head": "", "scope": "<repo-wide>",
                "error": f"bad commit sha: {exc}"}

    return {"restored": True, "head": head, "scope": "<repo-wide>", "error": None}
