#!/usr/bin/env python3
"""
Read-Only Live Transcript Watcher for Podman Qwen 4 Worker Runs (`qwen4-worker watch`).

Inspired by `kmkarakaya/qwen-subagent-for-claude/scripts/watch.mjs`:
  - Follows the active run's `audit_logs/<run_id>/transcript.jsonl` live (or the newest run).
  - Default mode: shows Qwen 4's messages, file writes/edits (`WRITE`, `EDIT`), tool errors (`!`),
    and the final completion summary.
  - `--all` mode: shows EVERY tool invocation (`read`, `grep`, `glob`, `$ cmd`, `EDIT`, `WRITE`).
  - Completely read-only: pressing Ctrl+C stops watching without touching the running worker!
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
AUDIT_ROOT = ROOT_DIR / "audit_logs"
ACTIVE_RUN_FILE = AUDIT_ROOT / ".active_run.json"

TOOL_LABELS: dict[str, str] = {
    "Bash": "$    ",
    "Read": "read ",
    "Write": "WRITE",
    "Edit": "EDIT ",
    "MultiEdit": "EDIT ",
    "Grep": "grep ",
    "Glob": "glob ",
    "LS": "ls   ",
}


def _short(text: str, limit: int = 160) -> str:
    flat = " ".join(str(text).split())
    return flat if len(flat) <= limit else flat[:limit] + "..."


def _now_ts() -> str:
    return dt.datetime.now().strftime("%H:%M:%S")


def format_stream_event(line: str, *, show_all: bool = False) -> list[str]:
    """Convert one Claude Code `stream-json` NDJSON line into concise human-readable watch lines."""
    line = line.strip()
    if not line:
        return []
    try:
        obj: dict[str, Any] = json.loads(line)
    except json.JSONDecodeError:
        return []

    ts = _now_ts()
    etype = obj.get("type")
    out: list[str] = []

    if etype == "system" and obj.get("subtype") == "init":
        model = obj.get("model", "qwen4")
        out.append(f"{ts}  [init] model={model} cwd={obj.get('cwd', '/workspace')}")
        return out

    if etype == "assistant":
        msg = obj.get("message") or {}
        for block in msg.get("content") or []:
            if not isinstance(block, dict):
                continue
            btype = block.get("type")
            if btype == "tool_use":
                name = str(block.get("name", "tool"))
                inp = block.get("input") or {}
                is_mutation = name in ("Write", "Edit", "MultiEdit")
                if not show_all and not is_mutation:
                    continue
                label = TOOL_LABELS.get(name, f"{name[:5]:<5}")
                if "command" in inp:
                    detail = _short(inp["command"], 140)
                elif "file_path" in inp:
                    detail = str(inp["file_path"])
                elif "path" in inp:
                    detail = str(inp["path"])
                elif "pattern" in inp:
                    detail = f"pattern={_short(inp['pattern'], 80)}"
                else:
                    detail = _short(json.dumps(inp, ensure_ascii=False), 120)
                out.append(f"{ts}  {label} {detail}")
            elif btype == "text":
                txt = str(block.get("text", "")).strip()
                if txt:
                    out.append(f"{ts}  qwen : {_short(txt, 220 if show_all else 320)}")

    elif etype == "user":
        msg = obj.get("message") or {}
        for block in msg.get("content") or []:
            if not isinstance(block, dict):
                continue
            if block.get("type") == "tool_result" and block.get("is_error"):
                content = block.get("content", "")
                if isinstance(content, list):
                    content = " ".join(str(x.get("text", "")) for x in content if isinstance(x, dict))
                out.append(f"{ts}  !ERR  {_short(str(content), 180)}")

    elif etype == "result":
        sub = obj.get("subtype", "done")
        turns = obj.get("num_turns", "?")
        dur_s = (obj.get("duration_ms") or 0) / 1000.0
        usage = obj.get("usage") or {}
        inp_t = usage.get("input_tokens", 0)
        cache_t = usage.get("cache_read_input_tokens", 0)
        out_t = usage.get("output_tokens", 0)
        out.append(
            f"{ts}  [DONE] status={sub} is_error={obj.get('is_error')} "
            f"turns={turns} time={dur_s:.1f}s tokens=in:{inp_t}+cache:{cache_t}/out:{out_t}"
        )

    return out


def find_target_transcript(audit_root: Path, run_id: str | None) -> tuple[str, Path] | None:
    if run_id:
        p = audit_root / run_id / "transcript.jsonl"
        return (run_id, p) if p.exists() else None

    active_file = audit_root / ".active_run.json"
    if active_file.exists():
        try:
            info = json.loads(active_file.read_text(encoding="utf-8"))
            tp = Path(info["transcript"])
            if tp.exists():
                return (str(info.get("run_id", tp.parent.name)), tp)
        except Exception:
            pass

    candidates = sorted(audit_root.glob("*/transcript.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)
    if candidates:
        return (candidates[0].parent.name, candidates[0])
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Watch a Qwen 4 Podman worker transcript live (read-only)")
    parser.add_argument("--all", "-a", dest="show_all", action="store_true", help="Show every tool read/grep/bash call")
    parser.add_argument("--run", dest="run_id", default="", help="Inspect a specific run_id inside audit_logs/")
    parser.add_argument("--no-follow", action="store_true", help="Print existing transcript events and exit")
    parser.add_argument("--lines", "-n", type=int, default=60, help="Initial tail event count (default: 60)")
    parser.add_argument("--audit-root", type=Path, default=AUDIT_ROOT)
    args = parser.parse_args()

    found = find_target_transcript(args.audit_root, args.run_id or None)
    if not found:
        print(f"[watch] No transcript.jsonl found under {args.audit_root} yet. Start a dispatch run first.")
        return 1

    run_id, transcript_path = found
    mode_note = "ALL tool calls + messages" if args.show_all else "messages, edits/writes & errors (use --all for every tool call)"
    print(f"== Watching run: {run_id}")
    print(f"== File        : {transcript_path}")
    print(f"== View        : {mode_note}  (read-only; Ctrl+C stops watching, NOT Qwen)")
    print("-" * 78)

    raw_text = transcript_path.read_text(encoding="utf-8", errors="replace")
    rendered: list[str] = []
    for raw_line in raw_text.splitlines():
        rendered.extend(format_stream_event(raw_line, show_all=args.show_all))
    for item in rendered[-args.lines :]:
        print(item, flush=True)

    if args.no_follow:
        return 0

    pos = len(raw_text.encode("utf-8"))
    remainder = ""
    try:
        while True:
            # Auto-switch if a newer active run starts (unless --run was pinned)
            if not args.run_id:
                latest = find_target_transcript(args.audit_root, None)
                if latest and latest[1] != transcript_path:
                    run_id, transcript_path = latest
                    pos = 0
                    remainder = ""
                    print(f"\n== Switched to new active run: {run_id} ==", flush=True)

            if transcript_path.exists():
                size = transcript_path.stat().st_size
                if size > pos:
                    with transcript_path.open("rb") as fh:
                        fh.seek(pos)
                        chunk = fh.read().decode("utf-8", errors="replace")
                        pos = fh.tell()
                    lines = (remainder + chunk).splitlines(keepends=True)
                    remainder = ""
                    for ln in lines:
                        if not ln.endswith("\n"):
                            remainder = ln
                            continue
                        for item in format_stream_event(ln, show_all=args.show_all):
                            print(item, flush=True)
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\n[watch] Stopped watching (worker unaffected).")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
