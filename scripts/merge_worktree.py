#!/usr/bin/env python3
"""Safe git worktree branch merge helper for the qwen4/* worker branch lifecycle.

Provides reusable functions and a small CLI used by ``qwen4-worker merge``:

- list_worker_branches(): all local branches matching ``qwen4/*``
- resolve_branch(): unique resolution of an exact/suffix/substring slug
- merge_worker_branch(): guarded merge (merge / no-ff / squash) with optional
  worktree removal + branch deletion after a successful merge

Safety rules:
- Refuses to merge when the working tree has uncommitted *tracked* modifications
  (unless --dry-run, which only reports dirty state).
- Aborts the merge cleanly (``git merge --abort``) on conflict and surfaces the
  conflict details in the raised RuntimeError.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

BRANCH_PREFIX = "qwen4/"


def _git(repo_dir: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    """Run a git command inside repo_dir and return the CompletedProcess."""
    return subprocess.run(
        ["git", "-C", str(repo_dir), *args],
        capture_output=True,
        text=True,
        check=check,
    )


def _ensure_repo(repo_dir: Path) -> None:
    proc = _git(repo_dir, "rev-parse", "--is-inside-work-tree", check=False)
    if proc.returncode != 0 or proc.stdout.strip() != "true":
        raise RuntimeError(f"Not a git repository: {repo_dir}")


def _worker_branches(repo_dir: Path) -> list[str]:
    """Return all local branches matching 'qwen4/*', sorted lexicographically."""
    proc = _git(repo_dir, "for-each-ref", "--format=%(refname:short)", "refs/heads/")
    branches = [b.strip() for b in proc.stdout.splitlines() if b.strip()]
    return sorted(b for b in branches if b.startswith(BRANCH_PREFIX))


def list_worker_branches(repo_dir: Path) -> list[str]:
    """Return all local git branches matching 'qwen4/*' sorted lexicographically."""
    _ensure_repo(repo_dir)
    return _worker_branches(repo_dir)


def resolve_branch(repo_dir: Path, target: str) -> str:
    """Resolve *target* to a unique local 'qwen4/*' branch name.

    Exact branch names win. Otherwise, 'qwen4/*' branches whose suffix (after
    the 'qwen4/' prefix) or substring uniquely match *target* are candidates.
    Raises ValueError with a clear message when 0 or >1 branches match.
    """
    _ensure_repo(repo_dir)
    branches = _worker_branches(repo_dir)

    if target in branches:
        return target

    candidates = [
        b
        for b in branches
        if b == f"{BRANCH_PREFIX}{target}" or b.endswith(target) or target in b
    ]
    # Prefer suffix matches over plain substring matches for clarity.
    suffix_hits = [b for b in candidates if b.endswith(target)]
    if suffix_hits:
        candidates = suffix_hits

    if not candidates:
        raise ValueError(
            f"No worker branch matching '{target}'. Available qwen4/* branches: "
            + (", ".join(branches) if branches else "<none>")
        )
    if len(candidates) > 1:
        raise ValueError(
            f"Ambiguous branch target '{target}' matches multiple qwen4/* branches: "
            + ", ".join(candidates)
        )
    return candidates[0]


def _is_dirty(repo_dir: Path) -> bool:
    proc = _git(repo_dir, "status", "--porcelain", "--untracked-files=no")
    return bool(proc.stdout.strip())


def _commits_ahead(repo_dir: Path, branch: str) -> int:
    proc = _git(repo_dir, "rev-list", "--count", "HEAD..{branch}".format(branch=branch), check=False)
    if proc.returncode != 0:
        return -1
    try:
        return int(proc.stdout.strip())
    except ValueError:
        return -1


def _worktrees_for_branch(repo_dir: Path, branch: str) -> list[str]:
    """Return worktree paths attached to *branch* (from 'git worktree list --porcelain')."""
    proc = _git(repo_dir, "worktree", "list", "--porcelain", check=False)
    if proc.returncode != 0:
        return []
    paths: list[str] = []
    block_path: str | None = None
    block_branch: str | None = None

    def flush() -> None:
        if block_path is not None and block_branch == branch:
            paths.append(block_path)

    for line in proc.stdout.splitlines():
        if line.startswith("worktree "):
            flush()
            block_path = line[len("worktree "):]
            block_branch = None
        elif line.startswith("branch refs/heads/"):
            block_branch = line[len("branch refs/heads/"):]
    flush()
    return paths


def _remove_worktrees_and_delete_branch(repo_dir: Path, branch: str) -> bool:
    """Remove attached worktrees for *branch*, then delete the branch. Returns True if deleted."""
    for wt_path in _worktrees_for_branch(repo_dir, branch):
        if Path(wt_path) == repo_dir.resolve():
            continue  # never remove the main worktree
        _git(repo_dir, "worktree", "remove", "--force", wt_path, check=False)
    proc = _git(repo_dir, "branch", "-d", branch, check=False)
    return proc.returncode == 0


def merge_worker_branch(
    repo_dir: Path,
    target: str,
    *,
    mode: str = "merge",
    delete_after: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Merge worker branch *target* into the current branch, safely.

    See module docstring for safety rules. Returns a result dict:
    dry-run -> {'branch', 'mode', 'dry_run': True, 'merged': False, 'dirty', 'commits_ahead'}
    real    -> {'branch', 'mode', 'dry_run': False, 'merged': True, 'deleted': bool}
    """
    if mode not in ("merge", "no-ff", "squash"):
        raise ValueError(f"Invalid merge mode: {mode!r} (expected merge|no-ff|squash)")

    repo_dir = Path(repo_dir)
    _ensure_repo(repo_dir)

    dirty = _is_dirty(repo_dir)
    if dirty and not dry_run:
        raise RuntimeError(
            "Refusing to merge: working tree has uncommitted tracked modifications. "
            "Commit or stash them first (or re-run with dry_run=True to inspect)."
        )

    branch = resolve_branch(repo_dir, target)

    if dry_run:
        return {
            "branch": branch,
            "mode": mode,
            "dry_run": True,
            "merged": False,
            "dirty": dirty,
            "commits_ahead": _commits_ahead(repo_dir, branch),
        }

    merge_cmd: list[str]
    if mode == "merge":
        merge_cmd = ["git", "merge", "--no-edit", branch]
    elif mode == "no-ff":
        merge_cmd = ["git", "merge", "--no-ff", "--no-edit", branch]
    else:  # squash
        merge_cmd = ["git", "merge", "--squash", branch]

    proc = subprocess.run(
        merge_cmd, cwd=str(repo_dir), capture_output=True, text=True, check=False
    )
    if proc.returncode != 0:
        # Abort cleanly for modes that leave MERGE_HEAD behind on conflict.
        if mode in ("merge", "no-ff"):
            subprocess.run(
                ["git", "merge", "--abort"], cwd=str(repo_dir), capture_output=True, text=True, check=False
            )
        details = (proc.stderr or proc.stdout).strip()
        raise RuntimeError(f"Merge of '{branch}' failed (mode={mode}):\n{details}")

    deleted = False
    if delete_after and mode != "squash":
        deleted = _remove_worktrees_and_delete_branch(repo_dir, branch)

    return {
        "branch": branch,
        "mode": mode,
        "dry_run": False,
        "merged": True,
        "deleted": deleted,
    }


def _default_repo_dir() -> Path:
    ws = os.environ.get("WORKSPACE_DIR", "").strip()
    return Path(ws) if ws else Path.cwd()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="merge_worktree.py",
        description="Safely merge a qwen4/* worker branch into the current branch.",
    )
    parser.add_argument("branch", nargs="?", default=None, help="Branch slug or exact branch name (optional)")
    parser.add_argument("--list", action="store_true", help="List available qwen4/* branches")
    parser.add_argument("--repo-dir", default=None, help="Repository directory (default: WORKSPACE_DIR or cwd)")
    parser.add_argument("--no-ff", dest="no_ff", action="store_true", help="Force a merge commit")
    parser.add_argument("--squash", action="store_true", help="Squash-merge (no automatic commit)")
    parser.add_argument("--delete", action="store_true", help="Remove worktree and delete branch after merge")
    parser.add_argument("--dry-run", action="store_true", help="Only report status; never mutate the repo")
    args = parser.parse_args(argv)

    repo_dir = Path(args.repo_dir) if args.repo_dir else _default_repo_dir()

    try:
        if args.list or not args.branch:
            branches = list_worker_branches(repo_dir)
            if not branches:
                print("No qwen4/* branches found.")
            else:
                print("\n".join(branches))
            return 0

        if args.no_ff and args.squash:
            parser.error("--no-ff and --squash are mutually exclusive")

        mode = "squash" if args.squash else ("no-ff" if args.no_ff else "merge")
        result = merge_worker_branch(
            repo_dir,
            args.branch,
            mode=mode,
            delete_after=args.delete,
            dry_run=args.dry_run,
        )
    except (RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    for key, value in result.items():
        print(f"{key}: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
