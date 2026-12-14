#!/usr/bin/env python3
"""
Parallel Multi-Worker Supervisor Dispatcher for Colab Qwen 4.

Runs multiple independent, strict-English work orders concurrently against the
persistent rootless Podman Claude Code worker and Colab Qwen 4 multi-slot server
(`parallel >= 2` in config/profiles.yaml).

Supports optional `--worktrees` mode: creates isolated git worktrees under
`<WORKSPACE_DIR>/.qwen4-worktrees/<batch_id>_<task_name>` on branches
`qwen4/<batch_id>/<task_name>` so parallel workers never overwrite each other's files.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import json
import os
import re
import secrets
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import yaml

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
AUDIT_ROOT = ROOT_DIR / "audit_logs"

sys.path.insert(0, str(SCRIPT_DIR))
import dispatch  # noqa: E402
import workspaces  # noqa: E402


def load_batch_spec(spec_path: Path) -> list[dict[str, Any]]:
    raw = spec_path.read_text(encoding="utf-8")
    data = yaml.safe_load(raw)
    if isinstance(data, dict) and "tasks" in data:
        tasks = data["tasks"]
    elif isinstance(data, list):
        tasks = data
    else:
        raise ValueError("Spec file must be a YAML/JSON list of task objects or a dict with a 'tasks' list.")

    if not isinstance(tasks, list) or not tasks:
        raise ValueError("Batch spec contains no tasks.")
    for idx, item in enumerate(tasks):
        if not isinstance(item, dict):
            raise ValueError(f"Task #{idx + 1} must be an object.")
        if not item.get("task") and not item.get("task_file"):
            raise ValueError(f"Task #{idx + 1} must provide 'task' or 'task_file'.")
        if item.get("test_cmd") and item.get("host_test_cmd"):
            raise ValueError(
                f"Task #{idx + 1} cannot specify both 'test_cmd' and 'host_test_cmd'. "
                "Use either 'host_test_cmd' or 'test_cmd' + 'test_on_host: true'."
            )
    return tasks


def create_git_worktree(workspace_dir: Path, rel_wt_path: Path, branch_name: str) -> Path:
    abs_wt = workspace_dir / rel_wt_path
    abs_wt.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        ["git", "worktree", "add", "-b", branch_name, str(abs_wt), "HEAD"],
        cwd=str(workspace_dir),
        text=True,
        capture_output=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"git worktree add failed for {branch_name}: {proc.stderr.strip()}")
    return abs_wt


def run_single_task(
    python_bin: str,
    env_file: Path,
    item: dict[str, Any],
    effective_workdir: str,
    dry_run: bool,
    test_on_host: bool = False,
    sandbox_mode: str | None = None,
    workspace: str = "",
    harness: str | None = None,
    no_fallback: bool = False,
) -> dict[str, Any]:
    task_name = str(item.get("task_name") or "worker-task")
    cmd = [
        python_bin,
        str(SCRIPT_DIR / "dispatch.py"),
        "--env-file",
        str(env_file),
        "--task-name",
        task_name,
        "--workdir",
        effective_workdir,
    ]
    eff_harness = item.get("harness") or harness
    if eff_harness:
        cmd.extend(["--harness", str(eff_harness)])
    if no_fallback or bool(item.get("no_fallback")):
        cmd.append("--no-fallback")
    if workspace:
        cmd.extend(["--workspace", workspace])
    if item.get("host_test_cmd"):
        cmd.extend(["--host-test-cmd", str(item["host_test_cmd"])])
    elif item.get("test_cmd"):
        cmd.extend(["--test-cmd", str(item["test_cmd"])])
        if test_on_host or bool(item.get("test_on_host")):
            cmd.append("--test-on-host")
    eff_sandbox = item.get("sandbox_mode") or sandbox_mode
    if eff_sandbox:
        cmd.extend(["--sandbox-mode", str(eff_sandbox)])
    if item.get("read_only"):
        cmd.append("--read-only")
    elif item.get("mode"):
        cmd.extend(["--mode", str(item["mode"])])
    if item.get("allowed_tools"):
        cmd.extend(["--allowed-tools", str(item["allowed_tools"])])
    if item.get("timeout"):
        cmd.extend(["--timeout", str(item["timeout"])])
    if item.get("model"):
        cmd.extend(["--model", str(item["model"])])
    if item.get("task_file"):
        cmd.extend(["--task-file", str(item["task_file"])])
    else:
        cmd.extend(["--task", str(item["task"])])
    if dry_run:
        cmd.append("--dry-run")

    t0 = time.monotonic()
    proc = subprocess.run(cmd, text=True, capture_output=True)
    elapsed = round(time.monotonic() - t0, 2)

    run_id_match = re.search(r"Run ID\s*:\s*(\S+)", proc.stdout)
    report_match = re.search(r"Audit report\s*:\s*(\S+)", proc.stdout)
    diff_match = re.search(r"Diff stats\s*:\s*.*?\(([^)]+)\)", proc.stdout)

    return {
        "task_name": task_name,
        "workdir": effective_workdir,
        "workspace": workspace,
        "branch": item.get("_branch", ""),
        "exit_code": proc.returncode,
        "latency_seconds": elapsed,
        "run_id": run_id_match.group(1) if run_id_match else "",
        "audit_report": report_match.group(1) if report_match else "",
        "diff_file": diff_match.group(1) if diff_match else "",
        "stdout": proc.stdout,
        "stderr": proc.stderr,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Execute multiple scoped English work orders in parallel")
    parser.add_argument("--spec", type=Path, required=True, help="YAML/JSON file describing parallel tasks")
    parser.add_argument("--max-workers", type=int, default=2, help="Max concurrent workers (match Colab parallel slots; default: 2)")
    parser.add_argument("--worktrees", action="store_true", help="Isolate each parallel worker in its own git worktree branch")
    parser.add_argument("--workspace", default="", help="Named workspace (own container/mount) for tasks without a per-task workspace")
    parser.add_argument("--test-on-host", action="store_true", help="Run task test_cmd commands on the host (uses project host .venv instead of container)")
    parser.add_argument("--harness", choices=("podman", "opencode", "auto"), default=None, help="Override worker harness for all tasks in the batch ('opencode', 'podman', or 'auto')")
    parser.add_argument("--no-fallback", action="store_true", help="Disable automatic OpenRouter fallback when Colab is offline")
    parser.add_argument("--sandbox-mode", choices=("container", "bwrap"), default=None, help="Override Claude sandbox mode for all tasks in the batch")
    parser.add_argument("--env-file", type=Path, default=ROOT_DIR / ".env")
    parser.add_argument("--dry-run", action="store_true", help="Validate all tasks in English and print execution plan without running")
    args = parser.parse_args()

    file_env = dispatch.load_env_file(args.env_file)
    global_workspace = (args.workspace or "").strip()
    workspace_entry: dict[str, str] | None = None
    if global_workspace:
        try:
            workspace_entry = workspaces.resolve(global_workspace)
        except (KeyError, ValueError) as exc:
            print(f"[parallel][ERROR] {exc}", file=sys.stderr)
            return 2
        workspace_dir = Path(workspace_entry["path"]).resolve()
    else:
        workspace_dir = Path(os.environ.get("WORKSPACE_DIR", file_env.get("WORKSPACE_DIR", str(ROOT_DIR)))).resolve()
    min_chars = int(os.environ.get("DISPATCH_MIN_PROMPT_CHARS", file_env.get("DISPATCH_MIN_PROMPT_CHARS", "24")))

    tasks = load_batch_spec(args.spec)
    task_workspaces = [str(item.get("workspace") or "").strip() for item in tasks]
    if not global_workspace and not any(task_workspaces):
        # Isolation is mandatory by default: auto-register the current git worktree
        # and route every task without an explicit workspace there.
        try:
            # Persist even for --dry-run: the child dispatch processes resolve this name.
            workspace_entry = workspaces.ensure_for_path(Path.cwd(), persist=True)
        except (KeyError, ValueError) as exc:
            print(f"[parallel][ERROR] {exc}", file=sys.stderr)
            return 2
        global_workspace = workspace_entry["name"]
        workspace_dir = Path(workspace_entry["path"]).resolve()

    # Pre-validate EVERY work order strictly in English before provisioning worktrees or running workers
    print(f"[parallel] Pre-validating {len(tasks)} English work orders ...")
    for idx, item in enumerate(tasks, start=1):
        text = (
            Path(item["task_file"]).read_text(encoding="utf-8")
            if item.get("task_file")
            else str(item["task"])
        )
        ok, errs, warns = dispatch.validate_english_work_order(text, min_chars=min_chars)
        name = item.get("task_name") or f"task-{idx}"
        for w in warns:
            print(f"[parallel][WARN][{name}] {w}", file=sys.stderr)
        if not ok:
            for e in errs:
                print(f"[parallel][ERROR][{name}] {e}", file=sys.stderr)
            return 2
    print("[parallel] All work orders passed Strict English validation.")

    batch_id = f"{dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{secrets.token_hex(2)}"
    work_items: list[tuple[dict[str, Any], str, str]] = []

    if args.worktrees:
        incompatible = [w for w in task_workspaces if w and w != global_workspace]
        if incompatible:
            raise SystemExit(
                "ERROR: per-task 'workspace' with --worktrees is not supported; "
                "use one workspace for the whole batch or run separate batches."
            )

    if args.worktrees and not args.dry_run:
        git_check = subprocess.run(
            ["git", "rev-parse", "--is-inside-work-tree"],
            cwd=str(workspace_dir),
            text=True,
            capture_output=True,
        )
        if git_check.returncode != 0:
            raise SystemExit(f"ERROR: --worktrees requires '{workspace_dir}' to be a git repository.")

    for idx, item in enumerate(tasks, start=1):
        slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", str(item.get("task_name") or f"task-{idx}")).strip("-").lower()
        sub_workdir = str(item.get("workdir") or ".").strip("/")
        if args.worktrees:
            rel_wt = Path(".qwen4-worktrees") / f"{batch_id}_{slug}"
            branch = f"qwen4/{batch_id}/{slug}"
            item["_branch"] = branch
            if not args.dry_run:
                create_git_worktree(workspace_dir, rel_wt, branch)
            eff_workdir = rel_wt.as_posix() if sub_workdir in ("", ".") else f"{rel_wt.as_posix()}/{sub_workdir}"
        else:
            eff_workdir = sub_workdir or "."
        eff_workspace = str(item.get("workspace") or global_workspace).strip()
        work_items.append((item, eff_workdir, eff_workspace))

    python_bin = str(ROOT_DIR / ".venv" / "bin" / "python")
    if not Path(python_bin).exists():
        python_bin = sys.executable

    print(
        f"[parallel] Launching batch '{batch_id}' ({len(work_items)} tasks, "
        f"max_workers={args.max_workers}, worktrees={args.worktrees}, dry_run={args.dry_run}) ..."
    )
    t_batch0 = time.monotonic()
    results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.max_workers)) as pool:
        futs = [
            pool.submit(
                run_single_task,
                python_bin,
                args.env_file,
                item,
                eff_wd,
                args.dry_run,
                args.test_on_host,
                args.sandbox_mode,
                eff_ws,
                args.harness,
                args.no_fallback,
            )
            for item, eff_wd, eff_ws in work_items
        ]
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            results.append(res)
            status_tag = "OK" if res["exit_code"] == 0 else f"ERR({res['exit_code']})"
            print(
                f"[parallel] Finished '{res['task_name']}' -> {status_tag} "
                f"({res['latency_seconds']:.2f}s) run_id={res['run_id'] or 'dry-run'} "
                f"workspace={res.get('workspace') or 'default'}"
            )

    total_s = round(time.monotonic() - t_batch0, 2)
    results.sort(key=lambda r: r["task_name"])

    if not args.dry_run:
        AUDIT_ROOT.mkdir(parents=True, exist_ok=True)
        summary_json = AUDIT_ROOT / f"{batch_id}_parallel_summary.json"
        summary_md = AUDIT_ROOT / f"{batch_id}_parallel_summary.md"
        summary_json.write_text(
            json.dumps(
                {
                    "batch_id": batch_id,
                    "workspace": str(workspace_dir),
                    "worktrees": args.worktrees,
                    "total_seconds": total_s,
                    "results": results,
                },
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        rows = []
        for r in results:
            rows.append(
                f"| `{r['task_name']}` | `{r['exit_code']}` | `{r['latency_seconds']:.2f}s` | "
                f"`{r['branch'] or r['workdir']}` | `{r['audit_report']}` | `{r['diff_file']}` |"
            )
        md_text = (
            f"# Parallel Supervisor Audit Summary — `{batch_id}`\n\n"
            f"- **Workspace:** `{workspace_dir}`\n"
            f"- **Worktree Isolation:** `{args.worktrees}`\n"
            f"- **Total Wall-Clock Time:** `{total_s:.2f}s`\n\n"
            f"| Task | Exit | Latency | Branch / Workdir | Audit Report | Diff |\n"
            f"| :--- | :--- | :--- | :--- | :--- | :--- |\n"
            + "\n".join(rows)
            + "\n\n## Mandatory Supervisor Audit Gate\n"
            "- Inspect EVERY task's `audit_report.md`, `changes.diff`, and `test_output.txt` before accepting or merging branches.\n"
            "- When done with worktree branches, run `qwen4-worker clean-worktrees`.\n"
        )
        summary_md.write_text(md_text, encoding="utf-8")
        print(f"\n[parallel] Batch summary written to: {summary_md}")

    failed = [r for r in results if r["exit_code"] != 0]
    if failed:
        for r in failed:
            print(f"[parallel][FAILED] {r['task_name']}:\n{r['stderr'][-1000:]}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
