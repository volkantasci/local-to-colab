#!/usr/bin/env python3
"""CLI for the per-workdir workspace registry (`qwen4-worker workspace ...`)."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import workspaces


def _registry(args: argparse.Namespace) -> Path | None:
    return Path(args.registry).expanduser() if args.registry else None


def main() -> int:
    parser = argparse.ArgumentParser(description="Manage independent Qwen4 worker workspaces")
    parser.add_argument("--registry", default="", help="Override registry path (default: ~/.config/qwen4-worker/workspaces.json)")
    sub = parser.add_subparsers(dest="command", required=True)

    p_add = sub.add_parser("add", help="Register a workspace path and its dedicated container")
    p_add.add_argument("name")
    p_add.add_argument("path")
    p_add.add_argument("--container", default="", help="Override container name (default: qwen4-claude-worker-<slug>)")

    p_list = sub.add_parser("list", help="List registered workspaces")
    p_list.add_argument("--json", action="store_true")

    p_remove = sub.add_parser("remove", help="Remove a workspace registration")
    p_remove.add_argument("name")
    p_remove.add_argument("--stop", action="store_true", help="Also stop and remove the workspace container")

    p_resolve = sub.add_parser("resolve", help="Print the workspace path and container name (tab-separated)")
    p_resolve.add_argument("name")

    p_auto = sub.add_parser("auto", help="Register/reuse an auto workspace for the current worktree")
    p_auto.add_argument("path", nargs="?", default=".")
    p_auto.add_argument("--json", action="store_true")

    args = parser.parse_args()
    registry = _registry(args)

    try:
        if args.command == "add":
            entry = workspaces.add(args.name, args.path, container=args.container, registry=registry)
            print(f"[workspace] Registered '{entry['name']}'")
            print(f"  path      : {entry['path']}")
            print(f"  container : {entry['container']}")
            print(f"  dispatch  : qwen4-worker dispatch --workspace {entry['name']} ...")
            print(f"  start     : WORKSPACE_DIR={entry['path']} WORKER_CONTAINER_NAME={entry['container']} ./scripts/worker.sh up")
            return 0

        if args.command == "list":
            rows = workspaces.list_entries(registry=registry)
            if args.json:
                print(json.dumps(rows, indent=2))
                return 0
            if not rows:
                print("[workspace] No registered workspaces.")
                return 0
            print(f"{'NAME':<20} {'CONTAINER':<36} PATH")
            for row in rows:
                print(f"{row['name']:<20} {row['container']:<36} {row['path']}")
            return 0

        if args.command == "remove":
            entry = workspaces.remove(args.name, registry=registry)
            if entry is None:
                print(f"[workspace] Unknown workspace '{args.name}'.", file=sys.stderr)
                return 1
            print(f"[workspace] Removed '{entry['name']}' from registry.")
            if args.stop:
                proc = subprocess.run(
                    ["podman", "rm", "-f", entry.get("container", "")],
                    text=True,
                    capture_output=True,
                )
                if proc.returncode == 0:
                    print(f"[workspace] Container '{entry.get('container')}' removed.")
                else:
                    print(
                        f"[workspace] Container remove skipped/failed (exit {proc.returncode}): "
                        f"{(proc.stderr or proc.stdout).strip()[:300]}",
                        file=sys.stderr,
                    )
            return 0

        if args.command == "resolve":
            entry = workspaces.resolve(args.name, registry=registry)
            print(f"{entry['path']}\t{entry['container']}")
            return 0

        if args.command == "auto":
            entry = workspaces.ensure_for_path(args.path, registry=registry)
            if args.json:
                print(json.dumps(entry, indent=2))
            else:
                print(f"{entry['name']}\t{entry['path']}\t{entry['container']}")
            return 0
    except (ValueError, KeyError) as exc:
        print(f"[workspace] ERROR: {exc}", file=sys.stderr)
        return 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
