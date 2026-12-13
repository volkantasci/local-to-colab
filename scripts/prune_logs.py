#!/usr/bin/env python3
"""
Prune old audit run directories under `audit_logs/`, keeping the N newest runs.

Run directory identification (deterministic, no deletion of non-run files):
  - A subdirectory of audit_root whose name starts with an 8-digit UTC date followed
    by 'T' (run IDs look like `20261213T101500Z_slug_ab12`), OR
  - A subdirectory containing `audit_report.json` or `audit_report.md`.

`INDEX.md` and any other non-run files are never deleted. Run directories are sorted
newest-first by directory name descending (run IDs start with UTC ISO timestamps
`YYYYMMDDTHHMMSSZ`, so name order == chronological order). After a real deletion of at
least one run directory, `audit_logs/INDEX.md` is rebuilt via `scripts/index_runs.py`.
"""

from __future__ import annotations

import argparse
import re
import shutil
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
AUDIT_ROOT = ROOT_DIR / "audit_logs"

sys.path.insert(0, str(SCRIPT_DIR))
import index_runs  # noqa: E402

RUN_ID_RE = re.compile(r"^\d{8}T")


def is_run_dir(path: Path) -> bool:
    """Return True if `path` is a run directory (timestamp-prefixed name or contains an audit report)."""
    if not path.is_dir():
        return False
    if RUN_ID_RE.match(path.name):
        return True
    return (path / "audit_report.json").exists() or (path / "audit_report.md").exists()


def list_run_dirs(audit_root: Path) -> list[Path]:
    """List run directories under audit_root sorted newest-first (name descending)."""
    if not audit_root.is_dir():
        return []
    runs = [p for p in audit_root.iterdir() if is_run_dir(p)]
    runs.sort(key=lambda p: p.name, reverse=True)
    return runs


def prune_audit_logs(audit_root: Path, keep: int = 20, dry_run: bool = False) -> dict[str, Any]:
    """Delete all but the newest `keep` run directories under audit_root.

    Never deletes INDEX.md or non-run files. Rebuilds INDEX.md after a real deletion.
    Returns {'kept': [names], 'deleted': [names], 'dry_run': bool}.
    """
    if keep < 0:
        raise ValueError("keep must be >= 0")

    audit_root = Path(audit_root)
    if not audit_root.is_dir():
        return {"kept": [], "deleted": [], "dry_run": dry_run}

    runs = list_run_dirs(audit_root)
    kept_paths = runs[:keep]
    stale_paths = runs[keep:]

    kept = [p.name for p in kept_paths]
    deleted: list[str] = []
    for p in stale_paths:
        # Safety guard: only delete directories strictly inside audit_root
        if dry_run:
            deleted.append(p.name)
            continue
        if not p.is_dir() or p.parent != audit_root or not is_run_dir(p):
            continue
        shutil.rmtree(p)
        deleted.append(p.name)

    if not dry_run and deleted:
        try:
            index_runs.rebuild_index(audit_root)
        except Exception as exc:  # noqa: BLE001
            print(f"[prune][WARN] Could not rebuild INDEX.md: {exc}", file=sys.stderr)

    summary = {"kept": kept, "deleted": deleted, "dry_run": dry_run}
    mode = "DRY-RUN" if dry_run else "PRUNED"
    print(
        f"[prune][{mode}] audit_root={audit_root} | kept={len(kept)} | "
        f"deleted={len(deleted)} | dry_run={dry_run}"
    )
    if kept:
        print(f"[prune] Kept newest {len(kept)} run(s): {', '.join(kept)}")
    if deleted:
        print(f"[prune] {'Would delete' if dry_run else 'Deleted'}: {', '.join(deleted)}")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Prune old audit run directories, keeping the N newest runs (never touches INDEX.md)."
    )
    parser.add_argument("--audit-root", type=Path, default=AUDIT_ROOT, help="Path to audit_logs/ root directory")
    parser.add_argument("--keep", type=int, default=20, help="Number of newest run directories to keep (default: 20, must be >= 0)")
    parser.add_argument("--dry-run", action="store_true", help="Only report what would be deleted; delete nothing")
    args = parser.parse_args()

    if args.keep < 0:
        parser.error("--keep must be >= 0")

    prune_audit_logs(args.audit_root, keep=args.keep, dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
