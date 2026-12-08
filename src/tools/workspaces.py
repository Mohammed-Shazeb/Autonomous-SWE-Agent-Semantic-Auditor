"""Create independent Git evidence for each run from the committed benchmark."""

from __future__ import annotations

import os
import hashlib
import subprocess
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from git import GitError, Repo

SRC = Path(__file__).resolve().parents[1]
BUNDLED_BENCHMARK = SRC.parent / "benchmark"
CALCULATOR_SEED = SRC / "fixtures" / "calculator.py"


def _fixture_tree(repo: Repo, target: Path):
    root = Path(repo.working_tree_dir).resolve()
    scope = target.relative_to(root)
    if (not scope.parts and root.name != "benchmark") or (
        scope.parts and scope.parts[0] != "benchmark"
    ):
        raise ValueError("select the committed benchmark directory")
    tree = repo.head.commit.tree
    tree = tree[scope.as_posix()] if scope.parts else tree
    if tree.type != "tree":
        raise ValueError("benchmark path must name a directory")
    return tree


def read_benchmark_catalog(repo_path: str | Path) -> str:
    """Read the issue catalog from the same committed tree used by the worker."""
    target = Path(repo_path).resolve()
    try:
        with Repo(target, search_parent_directories=True) as repo:
            blob = _fixture_tree(repo, target)["issues.md"]
            if blob.type != "blob" or blob.mode not in (0o100644, 0o100755):
                raise ValueError("issues.md must be a regular file")
            return blob.data_stream.read().decode("utf-8")
    except (GitError, KeyError, OSError, ValueError) as exc:
        raise ValueError(f"could not read committed benchmark catalog: {exc}") from exc


def _fixture_files(target: Path):
    """The shipped seed retains the planted defect already fixed in the demo checkout."""
    with Repo(target, search_parent_directories=True) as repo:
        tree = _fixture_tree(repo, target)
        for item in tree.traverse():
            if item.type == "tree":
                continue
            if item.type != "blob" or item.mode not in (0o100644, 0o100755):
                raise ValueError(f"unsupported benchmark entry: {item.path}")
            rel = Path(item.path).relative_to(tree.path)
            if target == BUNDLED_BENCHMARK and rel == Path("calculator.py"):
                body = CALCULATOR_SEED.read_bytes()
            else:
                body = item.data_stream.read()
            yield rel, body


def benchmark_revision(repo_path: str | Path) -> str:
    """Fingerprint the filenames and bytes of the inputs used for scoring."""
    digest = hashlib.sha256()
    for rel, body in sorted(_fixture_files(Path(repo_path).resolve())):
        digest.update(rel.as_posix().encode("utf-8") + b"\0")
        digest.update(hashlib.sha256(body).digest())
    return digest.hexdigest()


@contextmanager
def benchmark_workspace(repo_path: str | Path, *, include_catalog: bool = True):
    """Yield a temporary benchmark and never write to the caller's checkout."""
    target = Path(repo_path).resolve()
    with TemporaryDirectory(prefix="swe-auditor-") as temp:
        root = Path(temp)
        work = root / "benchmark"
        work.mkdir()
        try:
            for rel, body in _fixture_files(target):
                if not include_catalog and rel == Path("issues.md"):
                    continue
                dest = work / rel
                if not dest.resolve().is_relative_to(work) or ".git" in (
                    part.casefold() for part in rel.parts
                ):
                    raise ValueError(f"invalid benchmark path: {rel}")
                dest.parent.mkdir(parents=True, exist_ok=True)
                with dest.open("xb") as out:
                    out.write(body)

            # Independent index, author and config. User filters, templates and
            # hooks must never change the fixture or run during initialization.
            env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
            env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull)
            for args in (["init", "-q", "--template="], ["add", "--", "benchmark"],
                         ["-c", "user.name=Auditor", "-c", "user.email=auditor@localhost",
                          "commit", "--quiet", "-m", "Benchmark input"]):
                subprocess.run(["git", *args], cwd=root, env=env, check=True,
                               capture_output=True, timeout=30)
        except (GitError, KeyError, OSError, subprocess.SubprocessError, ValueError) as exc:
            raise ValueError(f"could not prepare benchmark snapshot: {exc}") from exc
        yield work
