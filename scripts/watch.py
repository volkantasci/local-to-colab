#!/usr/bin/env python3
"""
Read-Only Live Transcript Watcher for Podman Qwen 4 Worker Runs (`qwen4-worker watch`).

Features:
  - Follows the active run's `audit_logs/<run_id>/transcript.jsonl` live (or the newest run).
  - `--all` shows every tool invocation (read/grep/bash/...), otherwise only edits/writes/errors.
  - `--multi` follows every concurrently active run (parallel/batch dispatches) with a colored
    `[agent]` prefix per run; `--runs ID1,ID2` pins an explicit set.
  - `--list` prints active runs without following them.
  - `--color auto|always|never` controls ANSI colors; honors NO_COLOR.
  - Completely read-only: pressing Ctrl+C stops watching without touching the running worker.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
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

RESET = "\033[0m"
BOLD = "\033[1m"
DIM = "\033[2m"
FG: dict[str, str] = {
    "red": "\033[31m",
    "green": "\033[32m",
    "yellow": "\033[33m",
    "blue": "\033[34m",
    "magenta": "\033[35m",
    "cyan": "\033[36m",
    "white": "\033[37m",
    "bright_red": "\033[91m",
    "bright_green": "\033[92m",
    "bright_yellow": "\033[93m",
    "bright_blue": "\033[94m",
    "bright_magenta": "\033[95m",
    "bright_cyan": "\033[96m",
}
RUN_COLORS = (
    FG["cyan"],
    FG["magenta"],
    FG["yellow"],
    FG["bright_green"],
    FG["bright_blue"],
    FG["bright_magenta"],
    FG["bright_cyan"],
    FG["bright_yellow"],
)


def _paint(text: str, color: str, enabled: bool) -> str:
    return f"{color}{text}{RESET}" if enabled else str(text)


def _short(text: str, limit: int = 160) -> str:
    flat = " ".join(str(text).split())
    return flat if len(flat) <= limit else flat[:limit] + "..."


def _now_ts() -> str:
    return dt.datetime.now().strftime("%H:%M:%S")


def color_for_run(run_id: str) -> str:
    """Stable color assignment across processes/terminals (Python's hash() is randomized)."""
    digest = hashlib.md5(run_id.encode("utf-8")).hexdigest()
    return RUN_COLORS[int(digest[:8], 16) % len(RUN_COLORS)]


def run_short_label(run_id: str, limit: int = 20) -> str:
    """Compact agent label: task slug + 4-char run suffix, e.g. `fix-ci-web-mobile…:81a3`."""
    parts = run_id.split("_")
    if len(parts) >= 3:
        task = "_".join(parts[1:-1])
        suffix = parts[-1]
        if len(task) > limit - 5:
            task = task[: max(1, limit - 6)] + "…"
        return f"{task}:{suffix}"
    return run_id if len(run_id) <= limit else run_id[: limit - 1] + "…"


def _tool_color(name: str) -> str:
    return {
        "Bash": FG["yellow"],
        "Read": FG["blue"],
        "Write": FG["green"],
        "Edit": FG["green"],
        "MultiEdit": FG["green"],
        "Grep": FG["cyan"],
        "Glob": FG["cyan"],
        "LS": FG["blue"],
    }.get(name, FG["white"])


def format_stream_event(
    line: str,
    *,
    show_all: bool = False,
    run_id: str = "",
    color: bool = False,
    run_color: str = "",
) -> list[str]:
    """Convert one Claude Code `stream-json` NDJSON line into concise human-readable watch lines.

    `run_id` adds a colored agent prefix (used by --multi); when omitted the output is
    backward-compatible with the original single-run watcher.
    """
    line = line.strip()
    if not line:
        return []
    try:
        obj: dict[str, Any] = json.loads(line)
    except json.JSONDecodeError:
        return []

    ts = _paint(_now_ts(), DIM, color)
    prefix = ""
    if run_id:
        prefix = _paint(f"[{run_short_label(run_id)}]", run_color or color_for_run(run_id), color) + " "
    etype = obj.get("type")
    out: list[str] = []

    if etype == "system" and obj.get("subtype") == "init":
        model = obj.get("model", "qwen4")
        init_label = _paint("[init]", FG["cyan"], color)
        out.append(
            f"{prefix}{ts}  {init_label} model={model} cwd={obj.get('cwd', '/workspace')}"
        )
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
                raw_label = TOOL_LABELS.get(name, f"{name[:5]:<5}")
                label = _paint(raw_label, _tool_color(name), color)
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
                out.append(f"{prefix}{ts}  {label} {detail}")
            elif btype == "text":
                txt = str(block.get("text", "")).strip()
                if txt:
                    qwen_label = _paint("qwen ", BOLD, color)
                    if "REPORT COMPLETE" in txt:
                        txt = _paint(txt, FG["bright_green"], color)
                    out.append(
                        f"{prefix}{ts}  {qwen_label}: {_short(txt, 220 if show_all else 320)}"
                    )

    elif etype == "user":
        msg = obj.get("message") or {}
        for block in msg.get("content") or []:
            if not isinstance(block, dict):
                continue
            if block.get("type") == "tool_result" and block.get("is_error"):
                content = block.get("content", "")
                if isinstance(content, list):
                    content = " ".join(str(x.get("text", "")) for x in content if isinstance(x, dict))
                err_label = _paint("!ERR ", FG["bright_red"], color)
                out.append(f"{prefix}{ts}  {err_label} {_short(str(content), 180)}")

    elif etype == "result":
        sub = obj.get("subtype", "done")
        turns = obj.get("num_turns", "?")
        dur_s = (obj.get("duration_ms") or 0) / 1000.0
        usage = obj.get("usage") or {}
        inp_t = usage.get("input_tokens", 0)
        cache_t = usage.get("cache_read_input_tokens", 0)
        out_t = usage.get("output_tokens", 0)
        is_error = bool(obj.get("is_error"))
        done_color = FG["bright_red"] if is_error else FG["bright_green"]
        done_label = _paint("[DONE]", done_color, color)
        out.append(
            f"{prefix}{ts}  {done_label} status={sub} is_error={is_error} "
            f"turns={turns} time={dur_s:.1f}s tokens=in:{inp_t}+cache:{cache_t}/out:{out_t}"
        )

    # OpenCode `--format json` events
    elif etype == "step_start" and show_all:
        init_label = _paint("[step]", FG["cyan"], color)
        out.append(f"{prefix}{ts}  {init_label} session={obj.get('sessionID', '?')}")

    elif etype == "tool_use" and isinstance(obj.get("part"), dict):
        part = obj["part"]
        raw_name = str(part.get("tool") or "tool")
        norm_name = {
            "bash": "Bash",
            "shell": "Bash",
            "read": "Read",
            "write": "Write",
            "edit": "Edit",
            "grep": "Grep",
            "glob": "Glob",
            "list": "LS",
        }.get(raw_name.lower(), raw_name)
        state = part.get("state") if isinstance(part.get("state"), dict) else {}
        inp = state.get("input") if isinstance(state.get("input"), dict) else {}
        is_err = state.get("status") == "error" or bool(state.get("error"))
        is_mutation = norm_name in ("Write", "Edit", "MultiEdit")
        if is_err:
            err_label = _paint("!ERR ", FG["bright_red"], color)
            detail = _short(str(state.get("error") or state.get("output") or norm_name), 180)
            out.append(f"{prefix}{ts}  {err_label} {norm_name}: {detail}")
        elif show_all or is_mutation:
            raw_label = TOOL_LABELS.get(norm_name, f"{norm_name[:5]:<5}")
            label = _paint(raw_label, _tool_color(norm_name), color)
            if "command" in inp:
                detail = _short(inp["command"], 140)
            elif "filePath" in inp:
                detail = str(inp["filePath"])
            elif "file_path" in inp:
                detail = str(inp["file_path"])
            elif "path" in inp:
                detail = str(inp["path"])
            elif "pattern" in inp:
                detail = f"pattern={_short(inp['pattern'], 80)}"
            else:
                detail = _short(json.dumps(inp, ensure_ascii=False), 120)
            out.append(f"{prefix}{ts}  {label} {detail}")

    elif etype == "text" and isinstance(obj.get("part"), dict):
        txt = str(obj["part"].get("text") or "").strip()
        if txt:
            qwen_label = _paint("qwen ", BOLD, color)
            if "REPORT COMPLETE" in txt:
                txt = _paint(txt, FG["bright_green"], color)
            out.append(
                f"{prefix}{ts}  {qwen_label}: {_short(txt, 220 if show_all else 320)}"
            )

    elif etype == "step_finish" and isinstance(obj.get("part"), dict):
        part = obj["part"]
        toks = part.get("tokens") if isinstance(part.get("tokens"), dict) else {}
        cache_obj = toks.get("cache") if isinstance(toks.get("cache"), dict) else {}
        reason = part.get("reason", "done")
        is_err = reason == "error"
        done_color = FG["bright_red"] if is_err else FG["bright_green"]
        done_label = _paint("[STEP]", done_color, color)
        out.append(
            f"{prefix}{ts}  {done_label} reason={reason} "
            f"tokens=in:{toks.get('input', 0)}+cache:{cache_obj.get('read', 0)}/out:{toks.get('output', 0)}"
        )

    elif etype == "error":
        err_label = _paint("!ERR ", FG["bright_red"], color)
        out.append(f"{prefix}{ts}  {err_label} {_short(str(obj.get('error') or obj), 180)}")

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


def discover_active_runs(
    audit_root: Path,
    *,
    window_seconds: float = 900.0,
    include_active_file: bool = True,
) -> list[tuple[str, Path]]:
    """Find concurrently running agents: transcripts without a final audit report and recent mtime."""
    now = time.time()
    found: dict[str, Path] = {}
    for transcript in audit_root.glob("*/transcript.jsonl"):
        run_dir = transcript.parent
        if (run_dir / "audit_report.json").exists():
            continue  # completed run
        try:
            mtime = transcript.stat().st_mtime
        except OSError:
            continue
        if now - mtime <= window_seconds:
            found[run_dir.name] = transcript

    if include_active_file:
        active_file = audit_root / ".active_run.json"
        if active_file.exists():
            try:
                info = json.loads(active_file.read_text(encoding="utf-8"))
                p = Path(info["transcript"])
                if p.exists():
                    found.setdefault(str(info.get("run_id", p.parent.name)), p)
            except Exception:
                pass

    return sorted(found.items(), key=lambda item: item[1].stat().st_mtime)


def render_tail(
    transcript_path: Path,
    run_id: str,
    *,
    lines: int,
    show_all: bool,
    color: bool,
    run_color: str = "",
) -> int:
    """Print the last N rendered events and return the byte offset for follow mode."""
    raw_text = transcript_path.read_text(encoding="utf-8", errors="replace")
    rendered: list[str] = []
    for raw_line in raw_text.splitlines():
        rendered.extend(
            format_stream_event(
                raw_line,
                show_all=show_all,
                run_id=run_id,
                color=color,
                run_color=run_color,
            )
        )
    for item in rendered[-max(0, lines) :]:
        print(item, flush=True)
    return len(raw_text.encode("utf-8"))


def _resolve_color(mode: str) -> bool:
    if mode == "always":
        return True
    if mode == "never":
        return False
    return (
        not os.environ.get("NO_COLOR")
        and sys.stdout.isatty()
        and os.environ.get("TERM", "") != "dumb"
    )


def _parse_runs(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(",") if item.strip()]


def main() -> int:
    parser = argparse.ArgumentParser(description="Watch Qwen 4 Podman worker transcript(s) live (read-only)")
    parser.add_argument("--all", "-a", dest="show_all", action="store_true", help="Show every tool read/grep/bash call")
    parser.add_argument("--run", dest="run_id", default="", help="Inspect a specific run_id inside audit_logs/")
    parser.add_argument("--multi", "-m", action="store_true", help="Follow every concurrently active run (parallel/batch agents)")
    parser.add_argument("--runs", dest="run_ids", default="", help="Comma-separated run IDs to follow together (implies --multi)")
    parser.add_argument("--list", action="store_true", help="List currently active runs and exit")
    parser.add_argument("--no-follow", action="store_true", help="Print existing transcript events and exit")
    parser.add_argument("--lines", "-n", type=int, default=60, help="Initial tail event count per run (default: 60)")
    parser.add_argument("--color", choices=("auto", "always", "never"), default="auto", help="ANSI color mode (default: auto)")
    parser.add_argument("--active-window", type=float, default=900.0, help="Seconds of transcript silence before a run is no longer auto-discovered (default: 900)")
    parser.add_argument("--audit-root", type=Path, default=AUDIT_ROOT)
    args = parser.parse_args()

    if args.run_id and (args.multi or args.run_ids):
        parser.error("--run cannot be combined with --multi/--runs")

    color = _resolve_color(args.color)
    pinned_ids = _parse_runs(args.run_ids)
    multi = args.multi or bool(pinned_ids) or args.list

    if args.list:
        active = discover_active_runs(args.audit_root, window_seconds=args.active_window)
        if not active:
            print("[watch] No active runs found.")
            return 0
        print(_paint(f"== Active Qwen 4 runs ({len(active)}) ==", BOLD, color))
        for idx, (run_id, path) in enumerate(active):
            mtime = dt.datetime.fromtimestamp(path.stat().st_mtime).strftime("%H:%M:%S")
            print(
                f"  {_paint('●', RUN_COLORS[idx % len(RUN_COLORS)], color)} "
                f"{run_id}  last={mtime}  {path.parent}"
            )
        return 0

    targets: list[tuple[str, Path]] = []
    if pinned_ids:
        for run_id in pinned_ids:
            p = args.audit_root / run_id / "transcript.jsonl"
            if not p.exists():
                print(f"[watch] Transcript not found for run '{run_id}': {p}", file=sys.stderr)
                return 1
            targets.append((run_id, p))
    elif multi:
        targets = discover_active_runs(args.audit_root, window_seconds=args.active_window)
        if not targets:
            fallback = find_target_transcript(args.audit_root, args.run_id or None)
            if not fallback:
                print(f"[watch] No active runs or transcripts found under {args.audit_root}.")
                return 1
            targets = [fallback]
            print("[watch] No concurrent active runs found; following the newest transcript.")
    else:
        found = find_target_transcript(args.audit_root, args.run_id or None)
        if not found:
            print(f"[watch] No transcript.jsonl found under {args.audit_root} yet. Start a dispatch run first.")
            return 1
        targets = [found]

    mode_note = "ALL tool calls + messages" if args.show_all else "messages, edits/writes & errors (use --all for every tool call)"
    mode_label = "multi-agent" if (multi or len(targets) > 1) else "single-agent"
    print(_paint("== Qwen 4 live watch ==", BOLD, color))
    print(
        f"   mode: {mode_label} | agents: {len(targets)} | view: {mode_note} | "
        f"color: {'on' if color else 'off'} | read-only (Ctrl+C stops watching, NOT Qwen)"
    )
    run_colors: dict[str, str] = {
        run_id: RUN_COLORS[idx % len(RUN_COLORS)] for idx, (run_id, _path) in enumerate(targets)
    }
    for run_id, path in targets:
        print(f"   {_paint('●', run_colors[run_id], color)} {run_id}  {path.parent}")
    print("-" * 86)

    watchers: dict[str, dict[str, Any]] = {}
    for run_id, path in targets:
        pos = render_tail(
            path,
            run_id,
            lines=args.lines,
            show_all=args.show_all,
            color=color,
            run_color=run_colors[run_id],
        )
        watchers[str(path)] = {
            "run_id": run_id,
            "path": path,
            "pos": pos,
            "remainder": "",
            "color": run_colors[run_id],
        }

    if args.no_follow:
        return 0

    pinned = bool(pinned_ids or args.run_id)
    try:
        while True:
            # Single-run mode keeps the historical "switch to newest active run" behavior.
            if not multi and not pinned:
                latest = find_target_transcript(args.audit_root, None)
                if latest and str(latest[1]) not in watchers:
                    run_id, path = latest
                    used_colors = {w["color"] for w in watchers.values()}
                    new_color = next(
                        (c for c in RUN_COLORS if c not in used_colors),
                        RUN_COLORS[len(watchers) % len(RUN_COLORS)],
                    )
                    run_colors[run_id] = new_color
                    print(
                        f"\n{_paint('== switched to new active run ==', BOLD, color)} "
                        f"{_paint(run_id, new_color, color)}",
                        flush=True,
                    )
                    pos = render_tail(
                        path,
                        run_id,
                        lines=args.lines,
                        show_all=args.show_all,
                        color=color,
                        run_color=new_color,
                    )
                    watchers[str(path)] = {
                        "run_id": run_id,
                        "path": path,
                        "pos": pos,
                        "remainder": "",
                        "color": new_color,
                    }

            # Multi-run mode discovers new parallel agents as they start.
            if multi and not pinned_ids:
                for run_id, path in discover_active_runs(
                    args.audit_root, window_seconds=args.active_window
                ):
                    key = str(path)
                    if key in watchers:
                        continue
                    used_colors = {w["color"] for w in watchers.values()}
                    new_color = next(
                        (c for c in RUN_COLORS if c not in used_colors),
                        RUN_COLORS[len(watchers) % len(RUN_COLORS)],
                    )
                    run_colors[run_id] = new_color
                    watchers[key] = {
                        "run_id": run_id,
                        "path": path,
                        "pos": 0,
                        "remainder": "",
                        "color": new_color,
                    }
                    print(
                        f"\n{_paint('== new agent detected ==', BOLD, color)} "
                        f"{_paint(run_id, new_color, color)}",
                        flush=True,
                    )
                    watchers[key]["pos"] = render_tail(
                        path,
                        run_id,
                        lines=min(args.lines, 8),
                        show_all=args.show_all,
                        color=color,
                        run_color=new_color,
                    )

            for watcher in list(watchers.values()):
                path: Path = watcher["path"]
                if not path.exists():
                    continue
                size = path.stat().st_size
                if size <= watcher["pos"]:
                    continue
                with path.open("rb") as fh:
                    fh.seek(watcher["pos"])
                    chunk = fh.read().decode("utf-8", errors="replace")
                    watcher["pos"] = fh.tell()
                lines = (watcher["remainder"] + chunk).splitlines(keepends=True)
                watcher["remainder"] = ""
                for ln in lines:
                    if not ln.endswith("\n"):
                        watcher["remainder"] = ln
                        continue
                    for item in format_stream_event(
                        ln,
                        show_all=args.show_all,
                        run_id=watcher["run_id"],
                        color=color,
                        run_color=watcher.get("color", ""),
                    ):
                        print(item, flush=True)
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\n[watch] Stopped watching (worker unaffected).")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
