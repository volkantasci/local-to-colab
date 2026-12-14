#!/usr/bin/env python3
"""
Supervisor -> Podman Claude Code CLI (Colab Qwen 4) Headless Task Dispatcher.

Responsibilities:
  1. Enforce the Strict English Rule on all work orders sent from any Supervisor agent
     (Antigravity CLI, Claude Code CLI, OpenCode CLI, or human operator).
  2. Capture pre-dispatch repository git state so changed & newly created files are isolated.
  3. Execute the task non-interactively inside the persistent rootless Podman worker
     container via `podman exec ... claude --bare -p --output-format json`.
  4. Optionally run a verification test command inside the container after the worker exits.
  5. Automatically generate a complete Supervisor Audit Bundle under `audit_logs/<run_id>/`:
       - work_order.en.md
       - worker_response.json
       - changed_files.json
       - changes.diff  (git diff + unified diff of newly created files)
       - test_output.txt
       - final_response.md (full untruncated worker response)
       - audit_report.json
       - audit_report.md (with mandatory Supervisor Final Audit Gate checklist)
"""

from __future__ import annotations

import argparse
import datetime as dt
import difflib
import json
import os
import queue
import re
import secrets
import shutil
import signal
import subprocess
import sys
import threading
import time
import unicodedata
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
AUDIT_ROOT = ROOT_DIR / "audit_logs"
ACTIVE_RUN_FILE = AUDIT_ROOT / ".active_run.json"

sys.path.insert(0, str(SCRIPT_DIR))
import index_runs  # noqa: E402
import local_bridge  # noqa: E402
import opencode_setup  # noqa: E402
import workspaces  # noqa: E402

FORBIDDEN_PATH_PATTERNS = (
    re.compile(r"(^|/)\.env($|\.(?!example$))"),
    re.compile(r"(^|/)audit_logs/"),
    re.compile(r"(^|/)\.venv/"),
    re.compile(r"(^|/)node_modules/"),
    re.compile(r"(^|/)__pycache__/"),
    re.compile(r"\.(pem|key|secret)$", re.IGNORECASE),
    re.compile(r"(credentials|client_secret).*\.json$", re.IGNORECASE),
)

TEST_DECL_RE = re.compile(
    r"(?:^\s*(?:async\s+)?def\s+test_[A-Za-z0-9_]+\s*\(|^\s*(?:it|test)\s*\(|#\[test\])",
    re.MULTILINE,
)

# High-confidence non-English prose words (checked ONLY outside code blocks & paths)
NON_ENGLISH_STOPWORDS = {
    # Turkish
    "ve", "veya", "icin", "için", "olsun", "yap", "ekle", "duzelt", "düzelt",
    "dosya", "dosyayi", "dosyayı", "yaz", "olustur", "oluştur", "calistir", "çalıştır",
    "lutfen", "lütfen", "sonra", "olarak", "gibi", "degil", "değil", "gore", "göre",
    "hata", "kontrol", "bunu", "su", "şu", "bir", "bu", "ile", "kadar",
    # Spanish / Portuguese / French / German
    "por", "para", "con", "una", "esto", "archivo", "crear", "corregir", "despues",
    "avec", "pour", "dans", "fichier", "creer", "corriger", "veuillez",
    "und", "oder", "bitte", "datei", "erstellen", "pruefen", "prüfen", "nicht",
}

WORKER_SYSTEM_PROMPT = (
    "You are an autonomous software engineering WORKER executing a scoped English work order "
    "from a Supervisor agent inside a persistent container at /workspace. "
    "Follow these strict standing rules (full version in docs/WORKER_RULES.md):\n"
    "1. Scope & safety: write/delete ONLY inside /workspace and strictly within requested scope. "
    "Before any variable-based deletion (rm -rf / shutil.rmtree), verify the path is non-empty "
    "and resolves strictly inside /workspace. Never touch $HOME or forbidden secret files (.env, keys).\n"
    "2. Git hygiene: never git push, never open PRs, never switch/delete branches unless ordered; "
    "if committing, stage exact paths (`git add <file>`), never `git add -A` or `.`.\n"
    "3. Context budget: prefer Glob/Grep and targeted line ranges (offset/limit) instead of reading "
    "large generated files verbatim (.ipynb notebooks, uv.lock, package-lock.json, minified bundles). "
    "Read a file before editing it and avoid redundant re-reads.\n"
    "4. File writes: use the Write tool for new files and Edit for existing files; do not emit giant "
    "shell heredocs. If a file is longer than ~150 lines, or one tool input would exceed ~6 KB, write "
    "it in sequential chunks (skeleton first, then append or patch sections) and verify the final "
    "line count. A truncated tool call is a failed tool call; if that happens, split it into smaller "
    "chunks instead of repeating it unchanged.\n"
    "5. Two-strike stop rule: verify each checklist step (C1, C2, ...) before advancing; if the same "
    "check fails twice for the same root cause, stop looping and report BLOCKED with exact output.\n"
    "6. Honesty: the work order may be wrong — verify claims against real code. Never guess; write "
    "'NOT CHECKED: <reason>' or 'NOT DONE: <reason>'. Show real command output & exact test totals.\n"
    "7. No recursion: never invoke scripts/dispatch.py, scripts/worker.sh, qwen4-worker, or Colab CLI.\n"
    "8. End your concise English final summary (files changed, checklist status, real test totals, "
    "caveats) with the exact standalone final line: REPORT COMPLETE"
)


def load_env_file(env_path: Path) -> dict[str, str]:
    env: dict[str, str] = {}
    if not env_path.exists():
        return env
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in ("'", '"'):
            v = v[1:-1]
        env[k] = v
    return env


def strip_code_and_paths(text: str) -> str:
    """Remove fenced code blocks, inline code, URLs, and file paths before English prose validation."""
    cleaned = re.sub(r"```[\s\S]*?```", " ", text)
    cleaned = re.sub(r"`[^`\n]+`", " ", cleaned)
    cleaned = re.sub(r"https?://\S+", " ", cleaned)
    cleaned = re.sub(r"(?:/[\w.\-]+)+", " ", cleaned)
    return cleaned


def validate_english_work_order(text: str, min_chars: int = 24) -> tuple[bool, list[str], list[str]]:
    """
    Validate that the work order is written in clear, unambiguous English.
    Returns (is_valid, errors, warnings).
    """
    errors: list[str] = []
    warnings: list[str] = []

    stripped = text.strip()
    if len(stripped) < min_chars:
        errors.append(
            f"Work order is too short ({len(stripped)} chars < minimum {min_chars}). "
            "Provide detailed English requirements, target files, and acceptance criteria."
        )
        return False, errors, warnings

    prose = strip_code_and_paths(stripped)

    # Check for non-ASCII letters (Turkish diacritics, Cyrillic, CJK, Arabic, accented prose, etc.)
    non_ascii_letters: list[str] = []
    for ch in prose:
        if ord(ch) > 127:
            cat = unicodedata.category(ch)
            # Allow standard English typographic punctuation (em-dash, smart quotes, bullets, arrows)
            if cat.startswith("L"):
                non_ascii_letters.append(ch)
    if non_ascii_letters:
        sample = "".join(dict.fromkeys(non_ascii_letters))[:12]
        errors.append(
            f"Non-English alphabetic characters detected in work order prose: '{sample}'. "
            "Strict English Rule: all Supervisor -> Worker prompts MUST be written in English."
        )

    words = re.findall(r"[A-Za-zÀ-ÿğüşöçıİĞÜŞÖÇ']+", prose.lower())
    if len(words) < 5:
        errors.append("Work order prose must contain clear English instructions (at least 5 words).")
    else:
        non_en_hits = [w for w in words if w in NON_ENGLISH_STOPWORDS]
        ratio = len(non_en_hits) / max(1, len(words))
        if len(non_en_hits) >= 3 and ratio >= 0.08:
            unique_hits = sorted(set(non_en_hits))[:10]
            errors.append(
                f"Detected likely non-English prose words ({', '.join(unique_hits)}). "
                "Strict English Rule: rewrite the entire work order in clear English."
            )

    # Structural quality nudges (warnings only)
    lowered = stripped.lower()
    if not any(kw in lowered for kw in ("test", "verify", "acceptance", "criteria", "assert", "pytest")):
        warnings.append(
            "Work order does not explicitly mention verification/acceptance criteria. "
            "Consider specifying exact tests or checks for higher Worker accuracy."
        )

    return len(errors) == 0, errors, warnings


def run_host_cmd(cmd: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, cwd=str(cwd), text=True, capture_output=True)


def get_git_snapshot(repo_dir: Path) -> dict[str, Any]:
    """Snapshot git HEAD, tracked dirty paths, and untracked files before or after dispatch."""
    in_git = run_host_cmd(["git", "rev-parse", "--is-inside-work-tree"], repo_dir)
    if in_git.returncode != 0:
        return {"is_git": False, "head": None, "status_lines": [], "untracked": [], "modified": []}

    head = run_host_cmd(["git", "rev-parse", "--short", "HEAD"], repo_dir)
    status = run_host_cmd(["git", "status", "--porcelain=v1", "-uall"], repo_dir)
    lines = [l for l in status.stdout.splitlines() if l.strip()]
    untracked: list[str] = []
    modified: list[str] = []
    for line in lines:
        code = line[:2]
        path = line[3:].strip()
        if code == "??":
            untracked.append(path)
        else:
            modified.append(path)
    return {
        "is_git": True,
        "head": head.stdout.strip() if head.returncode == 0 else "(unborn)",
        "status_lines": lines,
        "untracked": sorted(untracked),
        "modified": sorted(modified),
    }


IGNORE_WALK_DIRS = {".git", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", "node_modules", ".venv"}


def snapshot_workdir_files(repo_dir: Path, workdir: Path) -> dict[str, str]:
    """Capture relative-path -> text snapshot of files inside target workdir (handles gitignored sandboxes)."""
    snap: dict[str, str] = {}
    if not workdir.exists():
        return snap
    for root, dirs, files in os.walk(workdir):
        dirs[:] = sorted(d for d in dirs if d not in IGNORE_WALK_DIRS)
        root_path = Path(root)
        for fname in sorted(files):
            if fname.endswith((".pyc", ".pyo")):
                continue
            fpath = root_path / fname
            try:
                if fpath.stat().st_size > 2 * 1024 * 1024:
                    continue
                rel = fpath.relative_to(repo_dir).as_posix()
                snap[rel] = fpath.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
    return snap


def build_combined_diff(
    repo_dir: Path,
    pre_snap: dict[str, Any],
    post_snap: dict[str, Any],
    pre_files: dict[str, str] | None = None,
    post_files: dict[str, str] | None = None,
) -> tuple[str, list[str]]:
    """Build a complete unified diff including tracked modifications, untracked files, and gitignored workdir edits."""
    parts: list[str] = []
    covered_paths: set[str] = set()

    if post_snap["is_git"]:
        diff_proc = run_host_cmd(["git", "diff", "--no-color"], repo_dir)
        if diff_proc.stdout.strip():
            parts.append(diff_proc.stdout)
        covered_paths.update(post_snap.get("modified", []))

        staged_proc = run_host_cmd(["git", "diff", "--cached", "--no-color"], repo_dir)
        if staged_proc.stdout.strip():
            parts.append("# --- STAGED DIFF ---\n" + staged_proc.stdout)

        pre_untracked = set(pre_snap.get("untracked", []))
        new_untracked = [p for p in post_snap.get("untracked", []) if p not in pre_untracked]
        for rel_path in new_untracked:
            covered_paths.add(rel_path)
            full_path = repo_dir / rel_path
            if not full_path.is_file():
                continue
            try:
                content = full_path.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
                udiff = "".join(
                    difflib.unified_diff(
                        [],
                        content,
                        fromfile="/dev/null",
                        tofile=f"b/{rel_path}",
                    )
                )
                if udiff:
                    parts.append(f"diff --git a/{rel_path} b/{rel_path}\nnew file\n{udiff}")
            except Exception as exc:
                parts.append(f"# Could not diff new file {rel_path}: {exc}\n")

    # Also diff target workdir filesystem snapshot (captures edits inside gitignored directories like sandbox/)
    pre_map = pre_files or {}
    post_map = post_files or {}
    for rel_path in sorted(set(pre_map) | set(post_map)):
        if rel_path in covered_paths:
            continue
        before = pre_map.get(rel_path)
        after = post_map.get(rel_path)
        if before == after:
            continue
        covered_paths.add(rel_path)
        from_lines = [] if before is None else before.splitlines(keepends=True)
        to_lines = [] if after is None else after.splitlines(keepends=True)
        from_name = "/dev/null" if before is None else f"a/{rel_path}"
        to_name = "/dev/null" if after is None else f"b/{rel_path}"
        udiff = "".join(difflib.unified_diff(from_lines, to_lines, fromfile=from_name, tofile=to_name))
        if udiff:
            header = "new file\n" if before is None else ("deleted file\n" if after is None else "")
            parts.append(f"diff --git a/{rel_path} b/{rel_path}\n{header}{udiff}")

    changed = sorted(covered_paths)
    return "\n".join(parts) if parts else "# No file changes detected.\n", changed


def parse_claude_json(raw_stdout: str) -> dict[str, Any]:
    """Parse Claude Code `--output-format json` stdout cleanly even if prefixed with warnings."""
    text = raw_stdout.strip()
    if not text:
        return {"parse_ok": False, "raw_text": ""}
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return {"parse_ok": True, **parsed}
        return {"parse_ok": True, "payload": parsed}
    except json.JSONDecodeError:
        # Try last JSON object line
        for line in reversed(text.splitlines()):
            line = line.strip()
            if line.startswith("{") and line.endswith("}"):
                try:
                    parsed = json.loads(line)
                    if isinstance(parsed, dict):
                        return {"parse_ok": True, **parsed}
                except json.JSONDecodeError:
                    continue
        return {"parse_ok": False, "raw_text": text}


def detect_forbidden_files(paths: list[str]) -> list[str]:
    """Return any changed/created file paths violating forbidden secret/cache patterns."""
    hits: list[str] = []
    for p in paths:
        norm = p.replace("\\", "/")
        if any(rx.search(norm) for rx in FORBIDDEN_PATH_PATTERNS):
            hits.append(norm)
    return sorted(set(hits))


def count_test_declarations(target_dir: Path) -> int:
    """Count test function declarations under target_dir (detects silently deleted tests)."""
    if not target_dir.exists():
        return 0
    total = 0
    for root, dirs, files in os.walk(target_dir):
        dirs[:] = [d for d in dirs if d not in IGNORE_WALK_DIRS]
        for fname in files:
            low = fname.lower()
            if not (
                low.startswith("test_")
                or ".test." in low
                or ".spec." in low
                or low.endswith("_test.py")
                or low.endswith("_test.go")
                or low.endswith("_test.rs")
            ):
                continue
            fpath = Path(root) / fname
            try:
                if fpath.stat().st_size > 1024 * 1024:
                    continue
                total += len(TEST_DECL_RE.findall(fpath.read_text(encoding="utf-8", errors="ignore")))
            except OSError:
                continue
    return total


def _parse_cargo_test(output_text: str) -> dict[str, Any] | None:
    """Parse `cargo test` output: 'test result: ok. 12 passed; 0 failed; 2 ignored; ...' (sums multi-crate lines)."""
    total_passed = 0
    total_failed = 0
    total_skipped = 0
    found = False
    for line in output_text.splitlines():
        if "test result:" not in line:
            continue
        m_p = re.search(r"(\d+)\s+passed", line)
        m_f = re.search(r"(\d+)\s+failed", line)
        m_i = re.search(r"(\d+)\s+ignored", line)
        if not (m_p or m_f or m_i):
            continue
        found = True
        total_passed += int(m_p.group(1)) if m_p else 0
        total_failed += int(m_f.group(1)) if m_f else 0
        total_skipped += int(m_i.group(1)) if m_i else 0  # cargo 'ignored' -> skipped
    if not found:
        return None
    return {
        "parsed": True,
        "passed": total_passed,
        "failed": total_failed,
        "skipped": total_skipped,
        "errors": 0,
    }


def _parse_jest_vitest(output_text: str) -> dict[str, Any] | None:
    """Parse jest/vitest summaries, e.g. 'Tests: 1 failed, 2 skipped, 15 passed, 18 total' or
    'Tests  12 passed (12)' or 'Tests  1 failed | 10 passed | 2 skipped (13)'."""
    passed = 0
    failed = 0
    skipped = 0
    found = False
    for line in output_text.splitlines():
        # Matches 'Tests:' (jest) and 'Tests  ' (vitest); deliberately NOT 'Test Suites:'
        if not re.match(r"^\s*Tests[\s:]", line):
            continue
        counts = re.findall(r"(\d+)\s+(passed|failed|skipped)", line)
        if not counts:
            continue
        found = True
        passed = failed = skipped = 0
        for n, kind in counts:
            if kind == "passed":
                passed = int(n)
            elif kind == "failed":
                failed = int(n)
            else:
                skipped = int(n)
    if not found:
        return None
    return {
        "parsed": True,
        "passed": passed,
        "failed": failed,
        "skipped": skipped,
        "errors": 0,
    }


def _parse_go_test(output_text: str) -> dict[str, Any] | None:
    """Parse `go test -v` output: count '--- PASS:', '--- FAIL:', and '--- SKIP:' lines."""
    passed = 0
    failed = 0
    skipped = 0
    for line in output_text.splitlines():
        if re.search(r"^\s*---\s+PASS:", line):
            passed += 1
        elif re.search(r"^\s*---\s+FAIL:", line):
            failed += 1
        elif re.search(r"^\s*---\s+SKIP:", line):
            skipped += 1
    if not (passed or failed or skipped):
        return None
    return {
        "parsed": True,
        "passed": passed,
        "failed": failed,
        "skipped": skipped,
        "errors": 0,
    }


def parse_test_summary(output_text: str) -> dict[str, Any]:
    """Deterministically parse pass/fail/skip totals from pytest, node:test, unittest, cargo test,
    jest/vitest, or go test output."""
    passed = 0
    failed = 0
    skipped = 0
    errors = 0
    parsed = False

    # Multi-runner deterministic parsers (checked first: their formats would otherwise be
    # mis-picked-up by the generic pytest-style line scan below).
    for runner_parser in (_parse_cargo_test, _parse_jest_vitest, _parse_go_test):
        runner_result = runner_parser(output_text)
        if runner_result is not None:
            return runner_result

    # pytest summary line e.g. "28 passed, 1 skipped in 0.04s" or "1 failed, 12 passed in 1.5s"
    for line in reversed(output_text.splitlines()):
        m_p = re.search(r"(\d+)\s+passed", line)
        m_f = re.search(r"(\d+)\s+failed", line)
        m_s = re.search(r"(\d+)\s+skipped", line)
        m_e = re.search(r"(\d+)\s+error", line)
        if m_p or m_f or m_s or m_e:
            passed = int(m_p.group(1)) if m_p else 0
            failed = int(m_f.group(1)) if m_f else 0
            skipped = int(m_s.group(1)) if m_s else 0
            errors = int(m_e.group(1)) if m_e else 0
            parsed = True
            break

    # node:test summary fallback ("# pass 42", "# fail 0", "# skipped 0")
    if not parsed:
        m_np = re.search(r"#\s+pass\s+(\d+)", output_text)
        m_nf = re.search(r"#\s+fail\s+(\d+)", output_text)
        m_ns = re.search(r"#\s+skipped\s+(\d+)", output_text)
        if m_np or m_nf:
            passed = int(m_np.group(1)) if m_np else 0
            failed = int(m_nf.group(1)) if m_nf else 0
            skipped = int(m_ns.group(1)) if m_ns else 0
            parsed = True

    return {
        "parsed": parsed,
        "passed": passed,
        "failed": failed,
        "skipped": skipped,
        "errors": errors,
    }


def detect_report_status(result_text: str) -> str:
    """Distinguish 'complete' (ends with REPORT COMPLETE) vs 'partial' vs 'missing'."""
    non_empty = [ln.strip() for ln in (result_text or "").splitlines() if ln.strip()]
    if not non_empty:
        return "missing"
    last_clean = re.sub(r"[\r\s*`_#:-]+", "", non_empty[-1]).upper()
    return "complete" if last_clean == "REPORTCOMPLETE" else "partial"


def extract_stream_telemetry(transcript_lines: list[str]) -> dict[str, Any]:
    """Extract final result, token usage, turns, tool calls, and tool failures from stream-json NDJSON.

    Supports both Claude Code CLI (`stream-json`) and OpenCode CLI (`opencode run --format json`).
    """
    tool_calls = 0
    tool_fails = 0
    unparsed_tool_inputs = 0
    unparsed_tool_names: dict[str, int] = {}
    result_event: dict[str, Any] = {}
    last_assistant_text = ""

    # OpenCode --format json accumulators
    oc_seen = False
    oc_turns = 0
    oc_in_tokens = 0
    oc_out_tokens = 0
    oc_cache_read = 0
    oc_first_ts: int | None = None
    oc_last_ts: int | None = None
    oc_is_error = False
    oc_text_parts: list[str] = []

    for raw in transcript_lines:
        raw = raw.strip()
        if not raw or not raw.startswith("{"):
            continue
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        etype = obj.get("type")
        if etype == "assistant":
            msg = obj.get("message") or {}
            for block in msg.get("content") or []:
                if not isinstance(block, dict):
                    continue
                if block.get("type") == "tool_use":
                    tool_calls += 1
                    tool_input = block.get("input")
                    if isinstance(tool_input, dict) and "__unparsedToolInput" in tool_input:
                        unparsed_tool_inputs += 1
                        tool_name = str(block.get("name") or "unknown")
                        unparsed_tool_names[tool_name] = unparsed_tool_names.get(tool_name, 0) + 1
                elif block.get("type") == "text" and block.get("text"):
                    last_assistant_text = str(block["text"])
        elif etype == "user":
            msg = obj.get("message") or {}
            for block in msg.get("content") or []:
                if isinstance(block, dict) and block.get("type") == "tool_result" and block.get("is_error"):
                    tool_fails += 1
        elif etype == "result":
            result_event = obj
        elif etype in ("step_start", "step_finish", "text", "tool_use", "error") and (
            "sessionID" in obj or "part" in obj or etype == "error"
        ):
            oc_seen = True
            ts_val = obj.get("timestamp")
            if isinstance(ts_val, (int, float)):
                ts_int = int(ts_val)
                if oc_first_ts is None:
                    oc_first_ts = ts_int
                oc_last_ts = ts_int
            part = obj.get("part") if isinstance(obj.get("part"), dict) else {}
            if etype == "text":
                txt = str(part.get("text") or obj.get("text") or "")
                if txt.strip():
                    oc_text_parts.append(txt)
                    last_assistant_text = txt
            elif etype == "tool_use":
                tool_calls += 1
                state = part.get("state") if isinstance(part.get("state"), dict) else {}
                if state.get("status") == "error" or state.get("error"):
                    tool_fails += 1
            elif etype == "step_finish":
                oc_turns += 1
                toks = part.get("tokens") if isinstance(part.get("tokens"), dict) else {}
                oc_in_tokens += int(toks.get("input") or 0)
                oc_out_tokens += int(toks.get("output") or 0)
                cache_obj = toks.get("cache") if isinstance(toks.get("cache"), dict) else {}
                oc_cache_read += int(cache_obj.get("read") or 0)
                if part.get("reason") == "error":
                    oc_is_error = True
            elif etype == "error":
                oc_is_error = True
                err_obj = obj.get("error")
                if err_obj:
                    oc_text_parts.append(str(err_obj))

    if result_event:
        usage = result_event.get("usage") or {}
        inp = usage.get("input_tokens") or 0
        cache = usage.get("cache_read_input_tokens") or 0
        cache_hit_pct = round((cache / (cache + inp)) * 100.0, 1) if (cache + inp) > 0 else 0.0
        return {
            "parse_ok": True,
            **result_event,
            "tool_calls": tool_calls,
            "tool_fails": tool_fails,
            "unparsed_tool_inputs": unparsed_tool_inputs,
            "unparsed_tool_names": unparsed_tool_names,
            "cache_hit_pct": cache_hit_pct,
        }

    if oc_seen:
        denom = oc_cache_read + oc_in_tokens
        cache_hit_pct = round((oc_cache_read / denom) * 100.0, 1) if denom > 0 else 0.0
        dur_ms = (oc_last_ts - oc_first_ts) if (oc_first_ts is not None and oc_last_ts is not None) else None
        final_text = last_assistant_text or ("\n".join(oc_text_parts))
        return {
            "parse_ok": True,
            "harness": "opencode",
            "is_error": oc_is_error,
            "num_turns": oc_turns,
            "duration_ms": dur_ms,
            "usage": {
                "input_tokens": oc_in_tokens,
                "output_tokens": oc_out_tokens,
                "cache_read_input_tokens": oc_cache_read,
            },
            "result": final_text,
            "tool_calls": tool_calls,
            "tool_fails": tool_fails,
            "unparsed_tool_inputs": unparsed_tool_inputs,
            "unparsed_tool_names": unparsed_tool_names,
            "cache_hit_pct": cache_hit_pct,
        }

    # Fallback: single JSON object or raw text
    fallback = parse_claude_json("\n".join(transcript_lines))
    fallback.setdefault("result", last_assistant_text)
    fallback["tool_calls"] = tool_calls
    fallback["tool_fails"] = tool_fails
    fallback["unparsed_tool_inputs"] = unparsed_tool_inputs
    fallback["unparsed_tool_names"] = unparsed_tool_names
    fallback["cache_hit_pct"] = 0.0
    return fallback


# Explicit Claude CLI settings override used under WORKER_SANDBOX_MODE=container (default).
# Rootless Podman (--userns=keep-id) already enforces filesystem/namespace isolation and blocks
# nested `bwrap --proc /proc` mounts (`Operation not permitted`), so project `.claude/settings.local.json`
# `sandbox.enabled: true` / `failIfUnavailable: true` must be explicitly overridden on CLI.
CONTAINER_SANDBOX_OVERRIDE_JSON = json.dumps(
    {"sandbox": {"enabled": False, "failIfUnavailable": False}},
    separators=(",", ":"),
)


def resolve_harness(requested: str | None, env_default: str = "podman") -> str:
    """Resolve effective worker harness: 'podman' or 'opencode' ('auto' prefers opencode when installed)."""
    raw = (requested or env_default or "podman").strip().lower()
    if raw == "auto":
        return "opencode" if shutil.which("opencode") else "podman"
    if raw not in ("podman", "opencode"):
        raise ValueError(f"Invalid harness {raw!r}. Expected 'podman', 'opencode', or 'auto'.")
    return raw


def resolve_opencode_route(
    env_file: Path,
    *,
    model: str,
    file_env: dict[str, str] | None = None,
    no_fallback: bool = False,
    probe_fn: Any = None,
) -> dict[str, Any]:
    """Choose Colab (primary) or OpenRouter 1M fallback (when Colab is offline) for --harness opencode."""
    env = file_env if file_env is not None else load_env_file(env_file)
    fb = local_bridge.resolve_openrouter_fallback_spec(env)
    fallback_allowed = bool(fb["enabled"]) and not no_fallback
    probe = probe_fn if probe_fn is not None else local_bridge.check_colab_alive

    colab_ok, reason = probe(env_file)
    if colab_ok:
        return {
            "route": "colab",
            "opencode_model": f"qwen4/{model}",
            "display_model": model,
            "reason": "colab_healthy",
            "needs_bridge": True,
        }
    if fallback_allowed:
        return {
            "route": "openrouter",
            "opencode_model": str(fb["opencode_model"]),
            "display_model": str(fb["opencode_model"]),
            "reason": reason,
            "needs_bridge": False,
        }
    raise RuntimeError(
        f"Colab endpoint is offline/unreachable ({reason}) and OpenRouter fallback is disabled. "
        "Start Colab with `qwen4-worker up` or enable OPENROUTER_FALLBACK=1."
    )


def resolve_test_execution_plan(
    test_cmd: str,
    host_test_cmd: str = "",
    test_on_host: bool = False,
    *,
    harness: str = "podman",
) -> tuple[str, str]:
    """Resolve effective verification command and execution runner ('container' or 'host')."""
    c_cmd = (test_cmd or "").strip()
    h_cmd = (host_test_cmd or "").strip()
    if c_cmd and h_cmd:
        raise ValueError(
            "Cannot specify both --test-cmd and --host-test-cmd. "
            "Use either --host-test-cmd '<cmd>' OR --test-cmd '<cmd>' --test-on-host."
        )
    default_host = test_on_host or (harness == "opencode")
    if h_cmd:
        return h_cmd, "host"
    if c_cmd:
        return c_cmd, ("host" if default_host else "container")
    return "", ("host" if default_host else "container")


def render_audit_markdown(report: dict[str, Any]) -> str:
    changed = report["changed_files"]
    changed_md = "\n".join(f"- `{f}`" for f in changed) if changed else "- *(none)*"
    test_block = "Not requested (`--test-cmd` / `--host-test-cmd` not passed)."
    if report["test_execution"]["ran"]:
        t = report["test_execution"]
        status_word = "PASSED" if t["exit_code"] == 0 else f"FAILED (exit {t['exit_code']})"
        runner_label = t.get("runner", "container")
        runner_cwd = t.get("workdir", "")
        runner_detail = f"`{runner_label}` (`{runner_cwd}`)" if runner_cwd else f"`{runner_label}`"
        test_block = (
            f"- **Command:** `{t['command']}`\n"
            f"- **Runner:** {runner_detail}\n"
            f"- **Status:** **{status_word}** (`{t['duration_seconds']:.2f}s`)\n"
            f"- **Output file:** `{t['output_file']}`"
        )

    usage = report["worker"].get("usage") or {}
    checks = report.get("checks") or {}
    worker_result = report["worker"].get("result_text") or report["worker"].get("stderr") or "(no output)"
    t_sum = checks.get("test_summary") or {}
    test_summary_line = (
        f"passed=`{t_sum.get('passed', 0)}` failed=`{t_sum.get('failed', 0)}` skipped=`{t_sum.get('skipped', 0)}`"
        if t_sum.get("parsed")
        else "unparsed"
    )
    forbidden = checks.get("forbidden_files_touched") or []
    unparsed_count = report["worker"].get("unparsed_tool_inputs", 0) or 0
    unparsed_names = report["worker"].get("unparsed_tool_names") or {}
    unparsed_detail = (
        ", ".join(f"{name} x{count}" for name, count in sorted(unparsed_names.items()))
        if unparsed_names
        else "none"
    )
    hygiene_lines = [
        f"- **Mode:** `{report.get('mode', 'code')}` | **Repo Changed:** `{checks.get('repo_changed', False)}` | **Read-Only Violation:** `{checks.get('read_only_violation', False)}`",
        f"- **Report Marker:** `{checks.get('report_status', 'unknown')}` (`REPORT COMPLETE` expected)",
        f"- **Forbidden Files Touched:** `{', '.join(forbidden) if forbidden else 'none'}`",
        f"- **Test Declarations (Before -> After):** `{checks.get('tests_before', 0)}` -> `{checks.get('tests_after', 0)}` (shrunk=`{checks.get('test_count_shrunk', False)}`)",
        f"- **Parsed Test Totals:** {test_summary_line}",
    ]

    worker_preview = worker_result.strip()[:4000]
    truncated = len(worker_result.strip()) > 4000
    truncation_note = (
        (
            f"> **NOTE:** The inline summary above was TRUNCATED at 4000 characters. "
            f"The full, untruncated worker final response is saved at: "
            f"`{report['artifacts'].get('final_response', 'N/A')}`"
        )
        if truncated
        else ""
    )

    return f"""# Supervisor Audit Report — `{report['run_id']}`

- **Timestamp (UTC):** {report['timestamp_utc']}
- **Overall Status:** **{report['status']}**
- **Harness:** `{report.get('harness', 'podman')}` | **Backend Route:** `{report.get('backend_route', 'colab')}`{f" (fallback: `{report.get('fallback_reason')}`)" if report.get('fallback_reason') else ""} | **Mode:** `{report.get('mode', 'code')}` | **Target Workdir:** `{report['container_workdir']}` | **Sandbox:** `{report.get('sandbox_mode', 'container')}`
- **Model / Profile:** `{report['model']}` (`{report['profile']}`)
- **Worker Exit Code:** `{report['worker']['exit_code']}` | **Stall Detected:** `{report['worker'].get('stalled', False)}`
- **Wall-Clock Latency:** `{report['worker']['latency_seconds']:.2f}s`
- **Turns / Tool Calls:** turns=`{report['worker'].get('num_turns', 'n/a')}` | tools=`{report['worker'].get('tool_calls', 'n/a')}` (fails=`{report['worker'].get('tool_fails', 0)}`)
- **Unparsed Tool Inputs:** `{unparsed_count}` ({unparsed_detail}; truncated or malformed tool-call JSON)
- **Token Usage:** input=`{usage.get('input_tokens', 'n/a')}` output=`{usage.get('output_tokens', 'n/a')}` cache_read=`{usage.get('cache_read_input_tokens', 'n/a')}` (cache_hit=`{report['worker'].get('cache_hit_pct', 0)}%`)
- **Revision Of:** `{report['revision_of'] or 'initial'}`

## Deterministic Script-Measured Checks
{chr(10).join(hygiene_lines)}

## Changed / Created Files ({len(changed)})
{changed_md}

## Artifacts
- Full unified diff: `{report['artifacts']['diff']}` (`{report['diff_stats']['lines']}` lines, `+{report['diff_stats']['added']}` / `-{report['diff_stats']['removed']}`)
- Live NDJSON transcript: `{report['artifacts'].get('transcript', 'N/A')}` (inspect via `qwen4-worker watch --run {report['run_id']} --all --no-follow`)
- Full worker final response: `{report['artifacts'].get('final_response', 'N/A')}`

## Automated Test Verification
{test_block}

## Worker Final Summary
```text
{worker_preview}
```
{truncation_note}

## Mandatory Supervisor Final Audit Gate Checklist (`docs/CHECK.md` & `docs/RUBRIC.md`)
Before accepting this work (or issuing a targeted English revision order), the Supervisor MUST verify:
- [ ] Read `{report['artifacts']['diff']}` line-by-line and confirm changes strictly match the English work order.
- [ ] Verify claims in Worker summary against actual code and `{report['artifacts'].get('transcript', 'transcript.jsonl')}` (`TRUSTED` / `TRUSTED WITH NOTES` / `NOT TRUSTED`).
- [ ] Confirm zero forbidden files, no shrunk/skipped tests, and clean host file ownership.
- [ ] *(Optional for major tasks)* Write `audit_logs/{report['run_id']}/score.json` and run `qwen4-worker score {report['run_id']}`.
- [ ] Decide: **ACCEPT** (report to user) OR **REVISE** (`qwen4-worker dispatch --revision-of {report['run_id']} ...`).
"""


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Dispatch a strict-English work order to the Podman Claude Code CLI worker backed by Colab Qwen 4."
    )
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--task", help="Inline English work order text")
    src.add_argument("--task-file", type=Path, help="Path to an English work order markdown/text file (or '-' for stdin)")

    parser.add_argument("--task-name", default="task", help="Short slug for audit directory naming")
    parser.add_argument("--harness", choices=("podman", "opencode", "auto"), default=None, help="Worker execution harness: 'opencode' (host OpenCode with skills/MCP/vision), 'podman' (isolated Podman Claude Code), or 'auto' (default: WORKER_HARNESS or 'podman')")
    parser.add_argument("--opencode-protocol", choices=("openai", "anthropic"), default=None, help="API protocol for --harness opencode: 'openai' (default; best for llama.cpp vision & tools) or 'anthropic'")
    parser.add_argument("--opencode-agent", default="", help="Optional OpenCode agent name for --harness opencode (e.g. 'qwen-worker')")
    parser.add_argument("--no-fallback", action="store_true", help="Disable automatic OpenRouter 1M fallback when Colab is offline (applies to --harness opencode)")
    parser.add_argument("--mode", choices=("code", "review"), default="code", help="Task mode: 'code' or strict read-only 'review'")
    parser.add_argument("--read-only", action="store_true", help="Shortcut for --mode review (fails hygiene check if repo changes)")
    parser.add_argument("--workdir", default=".", help="Subdirectory relative to /workspace inside container (default: .)")
    parser.add_argument("--workspace", default="", help="Workspace name or 'auto' (default: isolated auto workspace for the current worktree)")
    parser.add_argument("--test-cmd", default="", help="Shell command run after worker finishes (in container by default; add --test-on-host to run on host)")
    parser.add_argument("--test-on-host", action="store_true", help="Run --test-cmd on the host in <WORKSPACE_DIR>/<workdir> (uses host .venv/binaries instead of container)")
    parser.add_argument("--host-test-cmd", default="", help="Shell command run directly on the host in <WORKSPACE_DIR>/<workdir> (shortcut for --test-cmd + --test-on-host)")
    parser.add_argument("--sandbox-mode", choices=("container", "bwrap"), default=None, help="Claude sandbox policy inside worker: 'container' (default; rootless Podman boundary, disables nested bwrap) or 'bwrap' (honor project bwrap config)")
    parser.add_argument("--timeout", type=int, default=None, help="Hard timeout in seconds (0 = unlimited; default: WORKER_TIMEOUT_SECONDS or 1800)")
    parser.add_argument("--stall-minutes", type=float, default=None, help="Emit STALLED warning after N idle minutes with no transcript growth (0 = disable; default: 10)")
    parser.add_argument("--max-output-tokens", type=int, default=None, help="Max output tokens per turn (default: WORKER_MAX_OUTPUT_TOKENS or 16384)")
    parser.add_argument("--model", default=None, help="Model override (default: COLAB_SERVED_MODEL from .env)")
    parser.add_argument("--allowed-tools", default="", help="Optional comma-separated Claude Code --allowed-tools restriction")
    parser.add_argument("--revision-of", default="", help="Previous run_id if this is a targeted revision order")
    parser.add_argument("--env-file", type=Path, default=ROOT_DIR / ".env", help="Path to .env file")
    parser.add_argument("--shared", action="store_true", help="Use the legacy shared default container instead of an isolated workspace")
    parser.add_argument("--dry-run", action="store_true", help="Validate English prompt & print podman exec command without running")
    parser.add_argument("--skip-english-check", action="store_true", help="Bypass English validation (not recommended)")
    args = parser.parse_args()

    file_env = load_env_file(args.env_file)

    def cfg(key: str, default: str) -> str:
        return os.environ.get(key, file_env.get(key, default))

    if args.task is not None:
        work_order = args.task
    elif str(args.task_file) == "-":
        work_order = sys.stdin.read()
    else:
        work_order = args.task_file.read_text(encoding="utf-8")

    enforce_english = cfg("DISPATCH_ENFORCE_ENGLISH", "1") == "1" and not args.skip_english_check
    min_chars = int(cfg("DISPATCH_MIN_PROMPT_CHARS", "24"))
    if enforce_english:
        ok, errs, warns = validate_english_work_order(work_order, min_chars=min_chars)
        for w in warns:
            print(f"[dispatch][WARN] {w}", file=sys.stderr)
        if not ok:
            for e in errs:
                print(f"[dispatch][ERROR] {e}", file=sys.stderr)
            return 2

    container_name = cfg("WORKER_CONTAINER_NAME", "qwen4-claude-worker")
    base_url = cfg("COLAB_API_BASE_URL", "")
    api_key = cfg("COLAB_API_KEY", "")
    model = args.model or cfg("COLAB_SERVED_MODEL", "qwen4-35b-a3b")
    profile = cfg("COLAB_PROFILE", "pro-l4-24gb")
    task_mode = "review" if args.read_only else args.mode
    workspace_name = (args.workspace or "").strip()
    shared = bool(args.shared)
    if workspace_name and shared:
        print("[dispatch][ERROR] --workspace and --shared are mutually exclusive.", file=sys.stderr)
        return 2
    if workspace_name:
        try:
            workspace_entry = (
                workspaces.ensure_for_path(Path.cwd(), persist=not args.dry_run)
                if workspace_name == "auto"
                else workspaces.resolve(workspace_name)
            )
        except (KeyError, ValueError) as exc:
            print(f"[dispatch][ERROR] {exc}", file=sys.stderr)
            return 2
        workspace_name = workspace_entry["name"]
        container_name = workspace_entry["container"]
        workspace_dir = Path(workspace_entry["path"]).resolve()
    elif shared:
        workspace_dir = Path(cfg("WORKSPACE_DIR", str(ROOT_DIR))).resolve()
    else:
        # Isolation is mandatory by default: auto-register the current git worktree.
        try:
            workspace_entry = workspaces.ensure_for_path(Path.cwd(), persist=not args.dry_run)
        except (KeyError, ValueError) as exc:
            print(f"[dispatch][ERROR] {exc}", file=sys.stderr)
            return 2
        workspace_name = workspace_entry["name"]
        container_name = workspace_entry["container"]
        workspace_dir = Path(workspace_entry["path"]).resolve()
    timeout_s = args.timeout if args.timeout is not None else int(cfg("WORKER_TIMEOUT_SECONDS", "1800"))
    stall_minutes = (
        args.stall_minutes
        if args.stall_minutes is not None
        else float(cfg("WORKER_STALL_MINUTES", "10"))
    )
    max_output_tokens = (
        args.max_output_tokens
        if args.max_output_tokens is not None
        else int(cfg("WORKER_MAX_OUTPUT_TOKENS", "16384"))
    )
    permission_mode = cfg("WORKER_PERMISSION_MODE", "bypassPermissions")
    try:
        harness = resolve_harness(args.harness, cfg("WORKER_HARNESS", "podman"))
    except ValueError as exc:
        print(f"[dispatch][ERROR] {exc}", file=sys.stderr)
        return 2
    opencode_protocol = (args.opencode_protocol or cfg("OPENCODE_PROTOCOL", "openai")).strip().lower()
    if opencode_protocol not in ("openai", "anthropic"):
        print(f"[dispatch][ERROR] Invalid OPENCODE_PROTOCOL '{opencode_protocol}'. Expected 'openai' or 'anthropic'.", file=sys.stderr)
        return 2

    sandbox_mode = (args.sandbox_mode or cfg("WORKER_SANDBOX_MODE", "container")).strip().lower()
    if sandbox_mode not in ("container", "bwrap"):
        print(
            f"[dispatch][ERROR] Invalid WORKER_SANDBOX_MODE '{sandbox_mode}'. Expected 'container' or 'bwrap'.",
            file=sys.stderr,
        )
        return 2

    try:
        effective_test_cmd, test_runner = resolve_test_execution_plan(
            args.test_cmd,
            host_test_cmd=args.host_test_cmd,
            test_on_host=args.test_on_host,
            harness=harness,
        )
    except ValueError as exc:
        print(f"[dispatch][ERROR] {exc}", file=sys.stderr)
        return 2

    # Resolve container working directory safely inside /workspace
    rel_workdir = Path(args.workdir)
    if rel_workdir.is_absolute() or ".." in rel_workdir.parts:
        print("[dispatch][ERROR] --workdir must be a relative path inside /workspace without '..'", file=sys.stderr)
        return 2
    host_target_workdir = (workspace_dir / rel_workdir).resolve()
    container_workdir = "/workspace" if str(rel_workdir) in (".", "") else f"/workspace/{rel_workdir.as_posix()}"
    effective_workdir_display = str(host_target_workdir) if harness == "opencode" else container_workdir
    fb_spec = local_bridge.resolve_openrouter_fallback_spec(file_env)
    backend_route = "colab"
    fallback_reason = ""
    opencode_model_arg = f"qwen4/{model}"
    opencode_needs_bridge = True

    if not args.dry_run:
        if harness == "opencode":
            if shutil.which("opencode") is None:
                print(
                    "[dispatch][ERROR] `opencode` CLI not found on PATH. Install OpenCode or pass `--harness podman`.",
                    file=sys.stderr,
                )
                return 1
            try:
                route_info = resolve_opencode_route(
                    args.env_file,
                    model=model,
                    file_env=file_env,
                    no_fallback=args.no_fallback,
                )
            except RuntimeError as exc:
                print(f"[dispatch][ERROR] {exc}", file=sys.stderr)
                return 1
            backend_route = str(route_info["route"])
            opencode_model_arg = str(route_info["opencode_model"])
            opencode_needs_bridge = bool(route_info["needs_bridge"])
            if backend_route == "openrouter":
                fallback_reason = str(route_info["reason"])
                model = str(route_info["display_model"])
                print(
                    f"[dispatch][FALLBACK -> OpenRouter] Colab unavailable ({fallback_reason}); "
                    f"routing OpenCode directly to {opencode_model_arg} (1M context, OpenCode OpenRouter account).",
                    file=sys.stderr,
                    flush=True,
                )
            else:
                bridge_res = local_bridge.ensure_bridge_running(args.env_file)
                if not bridge_res.get("ok"):
                    print(
                        f"[dispatch][ERROR] Local loopback bridge could not start: {bridge_res.get('error', 'unknown')}",
                        file=sys.stderr,
                    )
                    return 1
        else:
            if not base_url or "replace-with" in base_url:
                print("[dispatch][ERROR] COLAB_API_BASE_URL is not configured in .env.", file=sys.stderr)
                return 1
            if not api_key or "replace-with" in api_key:
                print("[dispatch][ERROR] COLAB_API_KEY is not configured in .env.", file=sys.stderr)
                return 1
            # Verify the persistent Podman worker is running. For a named workspace,
            # start only that workspace's dedicated container; never touch the default one.
            ps = subprocess.run(["podman", "ps", "--format", "{{.Names}}"], text=True, capture_output=True)
            if container_name not in ps.stdout.splitlines():
                if workspace_name:
                    print(
                        f"[dispatch] Starting workspace '{workspace_name}' container "
                        f"'{container_name}' (mount={workspace_dir}) ..."
                    )
                    env = os.environ.copy()
                    env["WORKSPACE_DIR"] = str(workspace_dir)
                    env["WORKER_CONTAINER_NAME"] = container_name
                    env["ENV_FILE"] = str(args.env_file)
                    start = subprocess.run(
                        [str(ROOT_DIR / "scripts" / "worker.sh"), "up"],
                        env=env,
                        text=True,
                    )
                    if start.returncode != 0:
                        print(
                            f"[dispatch][ERROR] Could not start workspace container '{container_name}'.",
                            file=sys.stderr,
                        )
                        return 1
                else:
                    print(
                        f"[dispatch][ERROR] Worker container '{container_name}' is not running. "
                        "Start it with: ./scripts/worker.sh up",
                        file=sys.stderr,
                    )
                    return 1

    slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", args.task_name).strip("-").lower() or "task"
    run_id = f"{dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{slug}_{secrets.token_hex(2)}"
    audit_dir = AUDIT_ROOT / run_id

    worker_proc_env: dict[str, str] | None = None
    worker_proc_cwd: str | None = None
    bridge_url_display = local_bridge.bridge_base_url(args.env_file)

    if harness == "opencode":
        oc_prompt = f"{WORKER_SYSTEM_PROMPT}\n\n---\n\n{work_order}"
        worker_cmd = [
            "opencode",
            "--standalone",
            "run",
            "--format",
            "json",
            "--archived",
            "--auto",
            "--title",
            run_id,
            "--model",
            opencode_model_arg,
        ]
        if args.opencode_agent.strip():
            worker_cmd.extend(["--agent", args.opencode_agent.strip()])
        worker_cmd.append(oc_prompt)
        worker_proc_env = os.environ.copy()
        if opencode_needs_bridge:
            oc_overlay = opencode_setup.build_opencode_overlay(
                bridge_url=bridge_url_display,
                served_model=model,
                protocol=opencode_protocol,
                max_output_tokens=max_output_tokens,
                include_playwright=False,
                include_agent=False,
            )
            worker_proc_env["OPENCODE_CONFIG_CONTENT"] = json.dumps(oc_overlay, separators=(",", ":"))
        worker_proc_env["QWEN4_RUN_ID"] = run_id
        worker_proc_cwd = str(host_target_workdir)
    else:
        claude_cmd = [
            "claude",
            "--bare",
            "-p",
            "--output-format",
            "stream-json",
            "--verbose",
            "--permission-mode",
            permission_mode,
            "--no-session-persistence",
            "--model",
            model,
            "--append-system-prompt",
            WORKER_SYSTEM_PROMPT,
        ]
        if sandbox_mode == "container":
            claude_cmd.extend(["--settings", CONTAINER_SANDBOX_OVERRIDE_JSON])
        if args.allowed_tools.strip():
            claude_cmd.extend(["--allowed-tools", args.allowed_tools.strip()])
        claude_cmd.append(work_order)

        worker_cmd = [
            "podman",
            "exec",
            "-w",
            container_workdir,
            "-e",
            f"QWEN4_RUN_ID={run_id}",
            "-e",
            f"ANTHROPIC_BASE_URL={base_url}",
            "-e",
            f"ANTHROPIC_AUTH_TOKEN={api_key}",
            "-e",
            f"ANTHROPIC_API_KEY={api_key}",
            "-e",
            f"ANTHROPIC_MODEL={model}",
            "-e",
            f"ANTHROPIC_DEFAULT_OPUS_MODEL={model}",
            "-e",
            f"ANTHROPIC_DEFAULT_SONNET_MODEL={model}",
            "-e",
            f"ANTHROPIC_DEFAULT_HAIKU_MODEL={model}",
            "-e",
            f"CLAUDE_CODE_SUBAGENT_MODEL={model}",
            "-e",
            f"CLAUDE_CODE_MAX_OUTPUT_TOKENS={max_output_tokens}",
            "-e",
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1",
            "-e",
            "CLAUDE_CODE_ATTRIBUTION_HEADER=0",
            container_name,
            *claude_cmd,
        ]

    if args.dry_run:
        redacted = [
            re.sub(r"(TOKEN|KEY)=.*", r"\1=***REDACTED***", tok)
            for tok in worker_cmd
        ]
        print("[dispatch][DRY-RUN] English validation PASSED.")
        print(f"[dispatch][DRY-RUN] Harness  : {harness}" + (f" (protocol={opencode_protocol}, bridge={bridge_url_display})" if harness == "opencode" else ""))
        if harness == "opencode":
            fb_label = f"{fb_spec['opencode_model']} (enabled)" if (fb_spec["enabled"] and not args.no_fallback) else "disabled"
            print(f"[dispatch][DRY-RUN] Fallback : {fb_label}")
        print(f"[dispatch][DRY-RUN] Sandbox  : {'host' if harness == 'opencode' else sandbox_mode}")
        if effective_test_cmd:
            print(f"[dispatch][DRY-RUN] Test cmd : ({test_runner}) {effective_test_cmd}")
        print("[dispatch][DRY-RUN] Command:", " ".join(redacted[:-1]), "<WORK_ORDER>")
        return 0

    audit_dir.mkdir(parents=True, exist_ok=True)
    work_order_path = audit_dir / "work_order.en.md"
    work_order_path.write_text(work_order, encoding="utf-8")
    transcript_path = audit_dir / "transcript.jsonl"
    transcript_path.write_text("", encoding="utf-8")

    pre_snap = get_git_snapshot(workspace_dir)
    pre_files = snapshot_workdir_files(workspace_dir, host_target_workdir) if str(rel_workdir) not in (".", "") else {}
    tests_before = count_test_declarations(host_target_workdir)

    print(f"[dispatch] Run ID     : {run_id}")
    print(f"[dispatch] Harness    : {harness} | Route: {backend_route} | Mode: {task_mode} | Workspace: {workspace_dir}")
    if harness == "opencode":
        if backend_route == "openrouter":
            print(f"[dispatch] Host CWD   : {host_target_workdir} (OpenRouter 1M fallback: {opencode_model_arg})")
        else:
            print(f"[dispatch] Host CWD   : {host_target_workdir} (protocol={opencode_protocol}, bridge={bridge_url_display})")
    else:
        print(f"[dispatch] Container  : {container_name} (workdir={container_workdir}, sandbox={sandbox_mode})")
    if workspace_name:
        print(f"[dispatch] Workspace  : {workspace_name} ({workspace_dir})")
    ep_display = "openrouter (OpenCode account)" if backend_route == "openrouter" else (bridge_url_display if harness == "opencode" else base_url)
    print(f"[dispatch] Endpoint   : {ep_display} (model={model}, profile={profile})")
    print(f"[dispatch] Live watch : qwen4-worker watch --run {run_id} --all")
    print(f"[dispatch] Dispatching English work order ({len(work_order)} chars) ...")

    def _kill_in_container_run() -> None:
        """Terminate ONLY the in-container claude process tagged with QWEN4_RUN_ID=<run_id>."""
        if harness != "podman":
            return
        killer = (
            f"for p in /proc/[0-9]*/environ; do "
            f"  if grep -qz 'QWEN4_RUN_ID={run_id}' \"$p\" 2>/dev/null; then "
            f"    pid=\"${{p#/proc/}}\"; pid=\"${{pid%/environ}}\"; "
            f"    kill -TERM \"$pid\" 2>/dev/null || true; "
            f"  fi; "
            f"done"
        )
        subprocess.run(["podman", "exec", container_name, "bash", "-lc", killer], capture_output=True, timeout=10)

    t0 = time.monotonic()
    timed_out = False
    interrupted = False
    stalled = False
    transcript_lines: list[str] = []
    stderr_chunks: list[str] = []

    proc = subprocess.Popen(
        worker_cmd,
        cwd=worker_proc_cwd,
        env=worker_proc_env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=1,
    )
    try:
        ACTIVE_RUN_FILE.write_text(
            json.dumps(
                {
                    "run_id": run_id,
                    "task_name": args.task_name,
                    "workspace": workspace_name,
                    "mode": task_mode,
                    "pid": os.getpid(),
                    "transcript": str(transcript_path),
                    "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    except OSError:
        pass

    line_q: queue.Queue[tuple[str, str | None]] = queue.Queue()

    def _reader(stream: Any, tag: str) -> None:
        try:
            for ln in iter(stream.readline, ""):
                line_q.put((tag, ln))
        finally:
            line_q.put((tag, None))

    t_out = threading.Thread(target=_reader, args=(proc.stdout, "out"), daemon=True)
    t_err = threading.Thread(target=_reader, args=(proc.stderr, "err"), daemon=True)
    t_out.start()
    t_err.start()

    def _on_signal(signum: int, _frame: Any) -> None:
        nonlocal interrupted
        interrupted = True
        try:
            proc.terminate()
        except Exception:
            pass
        try:
            _kill_in_container_run()
        except Exception:
            pass
        raise KeyboardInterrupt(f"Received signal {signum}")

    prev_sigterm = signal.signal(signal.SIGTERM, _on_signal)
    last_activity = t0
    stall_warned = False
    closed_streams = 0
    exit_code = 0

    try:
        with transcript_path.open("a", encoding="utf-8") as tfh:
            while closed_streams < 2:
                now = time.monotonic()
                if timeout_s > 0 and (now - t0) > timeout_s:
                    timed_out = True
                    proc.terminate()
                    _kill_in_container_run()
                    exit_code = 124
                    stderr_chunks.append(f"\n[dispatch] Timed out after {timeout_s}s; terminated in-container worker.")
                    break
                if stall_minutes > 0 and not stall_warned and (now - last_activity) >= stall_minutes * 60.0:
                    stalled = True
                    stall_warned = True
                    print(
                        f"[dispatch][STALLED] No transcript output for {stall_minutes:.1f} min "
                        f"(inspect with: qwen4-worker watch --run {run_id} --all)",
                        file=sys.stderr,
                        flush=True,
                    )
                try:
                    tag, ln = line_q.get(timeout=1.0)
                except queue.Empty:
                    if proc.poll() is not None and not t_out.is_alive() and not t_err.is_alive():
                        break
                    continue
                if ln is None:
                    closed_streams += 1
                    continue
                last_activity = time.monotonic()
                if tag == "out":
                    transcript_lines.append(ln)
                    tfh.write(ln)
                    tfh.flush()
                else:
                    stderr_chunks.append(ln)
        if not timed_out:
            exit_code = proc.wait(timeout=15)
        else:
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
    except KeyboardInterrupt:
        interrupted = True
        proc.terminate()
        _kill_in_container_run()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
        exit_code = 130
        stderr_chunks.append("\n[dispatch] Interrupted by signal; cleaned up in-container worker.")
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)
        try:
            if ACTIVE_RUN_FILE.exists():
                cur = json.loads(ACTIVE_RUN_FILE.read_text(encoding="utf-8"))
                if cur.get("run_id") == run_id:
                    ACTIVE_RUN_FILE.unlink()
        except Exception:
            pass

    latency_s = round(time.monotonic() - t0, 2)
    stderr_text = "".join(stderr_chunks)
    parsed = extract_stream_telemetry(transcript_lines)
    worker_resp_path = audit_dir / "worker_response.json"
    worker_resp_path.write_text(
        json.dumps(
            {
                "exit_code": exit_code,
                "timed_out": timed_out,
                "interrupted": interrupted,
                "stalled": stalled,
                "latency_seconds": latency_s,
                "parsed": parsed,
                "stderr": stderr_text,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    # Capture git diff, newly created untracked files, and gitignored workdir diffs
    post_snap = get_git_snapshot(workspace_dir)
    post_files = snapshot_workdir_files(workspace_dir, host_target_workdir) if str(rel_workdir) not in (".", "") else {}
    diff_text, changed_files = build_combined_diff(
        workspace_dir, pre_snap, post_snap, pre_files=pre_files, post_files=post_files
    )
    diff_path = audit_dir / "changes.diff"
    diff_path.write_text(diff_text, encoding="utf-8")

    changed_files_path = audit_dir / "changed_files.json"
    changed_files_path.write_text(
        json.dumps({"pre": pre_snap, "post": post_snap, "changed_files": changed_files}, indent=2) + "\n",
        encoding="utf-8",
    )

    diff_lines = diff_text.splitlines()
    added_lines = sum(1 for l in diff_lines if l.startswith("+") and not l.startswith("+++"))
    removed_lines = sum(1 for l in diff_lines if l.startswith("-") and not l.startswith("---"))

    # Optional automated post-task verification tests (in container or on host)
    test_info: dict[str, Any] = {
        "ran": False,
        "runner": test_runner,
        "workdir": str(host_target_workdir) if test_runner == "host" else container_workdir,
        "command": effective_test_cmd,
        "exit_code": None,
        "duration_seconds": 0.0,
        "output_file": "",
    }
    test_output_path: Path | None = None
    test_combined_output = ""
    if effective_test_cmd:
        test_cwd_display = str(host_target_workdir) if test_runner == "host" else container_workdir
        if test_runner == "host":
            print(f"[dispatch] Running verification command on host ({host_target_workdir}): {effective_test_cmd}")
            t_test0 = time.monotonic()
            t_proc = subprocess.run(
                ["bash", "-lc", effective_test_cmd],
                cwd=str(host_target_workdir),
                text=True,
                capture_output=True,
                timeout=300,
            )
        else:
            print(f"[dispatch] Running verification command inside container ({container_workdir}): {effective_test_cmd}")
            t_test0 = time.monotonic()
            t_proc = subprocess.run(
                ["podman", "exec", "-w", container_workdir, container_name, "bash", "-lc", effective_test_cmd],
                text=True,
                capture_output=True,
                timeout=300,
            )
        test_dur = round(time.monotonic() - t_test0, 2)
        test_combined_output = t_proc.stdout + "\n" + t_proc.stderr
        test_output_path = audit_dir / "test_output.txt"
        test_output_path.write_text(
            f"$ {effective_test_cmd}\n"
            f"[runner={test_runner}, cwd={test_cwd_display}, exit_code={t_proc.returncode}, duration={test_dur}s]\n\n"
            f"=== STDOUT ===\n{t_proc.stdout}\n\n=== STDERR ===\n{t_proc.stderr}\n",
            encoding="utf-8",
        )
        test_info = {
            "ran": True,
            "runner": test_runner,
            "workdir": test_cwd_display,
            "command": effective_test_cmd,
            "exit_code": t_proc.returncode,
            "duration_seconds": test_dur,
            "output_file": str(test_output_path),
        }

    # Deterministic script-measured hygiene & test checks
    tests_after = count_test_declarations(host_target_workdir)
    forbidden_touched = detect_forbidden_files(changed_files)
    repo_changed = len(changed_files) > 0
    read_only_violation = (task_mode == "review") and repo_changed
    test_count_shrunk = (task_mode == "code") and (tests_after < tests_before)
    test_summary = parse_test_summary(test_combined_output) if test_info["ran"] else {"parsed": False}
    result_text = str(parsed.get("result") or parsed.get("raw_text", ""))
    report_status = detect_report_status(result_text)

    # Always persist the FULL (untruncated) worker final response for audit (stderr fallback if empty)
    final_response_text = result_text if result_text.strip() else stderr_text
    final_response_path = audit_dir / "final_response.md"
    final_response_path.write_text(final_response_text, encoding="utf-8")

    checks_obj: dict[str, Any] = {
        "repo_changed": repo_changed,
        "read_only_violation": read_only_violation,
        "forbidden_files_touched": forbidden_touched,
        "tests_before": tests_before,
        "tests_after": tests_after,
        "test_count_shrunk": test_count_shrunk,
        "test_summary": test_summary,
        "report_status": report_status,
    }

    is_error = bool(parsed.get("is_error")) or exit_code != 0 or timed_out or interrupted
    tests_failed = test_info["ran"] and test_info["exit_code"] != 0
    hygiene_failed = bool(forbidden_touched) or read_only_violation or test_count_shrunk
    if is_error:
        overall_status = "WORKER_FAILED"
    elif hygiene_failed:
        overall_status = "HYGIENE_VIOLATION_NEEDS_AUDIT"
    elif tests_failed:
        overall_status = "TESTS_FAILED_NEEDS_AUDIT"
    else:
        overall_status = "COMPLETED_PENDING_SUPERVISOR_AUDIT"

    report: dict[str, Any] = {
        "run_id": run_id,
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "harness": harness,
        "backend_route": backend_route,
        "fallback_reason": fallback_reason or None,
        "mode": task_mode,
        "status": overall_status,
        "profile": profile,
        "model": model,
        "container_name": "" if harness == "opencode" else container_name,
        "container_workdir": effective_workdir_display,
        "workspace": workspace_name,
        "workspace_dir": str(workspace_dir),
        "shared_container": shared,
        "sandbox_mode": "host" if harness == "opencode" else sandbox_mode,
        "revision_of": args.revision_of or None,
        "changed_files": changed_files,
        "diff_stats": {
            "lines": len(diff_lines),
            "added": added_lines,
            "removed": removed_lines,
        },
        "checks": checks_obj,
        "worker": {
            "exit_code": exit_code,
            "timed_out": timed_out,
            "interrupted": interrupted,
            "stalled": stalled,
            "latency_seconds": latency_s,
            "duration_ms": parsed.get("duration_ms"),
            "num_turns": parsed.get("num_turns"),
            "tool_calls": parsed.get("tool_calls"),
            "tool_fails": parsed.get("tool_fails"),
            "unparsed_tool_inputs": parsed.get("unparsed_tool_inputs", 0),
            "unparsed_tool_names": parsed.get("unparsed_tool_names") or {},
            "cache_hit_pct": parsed.get("cache_hit_pct"),
            "is_error": parsed.get("is_error"),
            "usage": parsed.get("usage"),
            "result_text": result_text,
            "stderr": stderr_text,
        },
        "test_execution": test_info,
        "artifacts": {
            "dir": str(audit_dir),
            "work_order": str(work_order_path),
            "transcript": str(transcript_path),
            "worker_response": str(worker_resp_path),
            "diff": str(diff_path),
            "changed_files": str(changed_files_path),
            "test_output": str(test_output_path) if test_output_path else "",
            "final_response": str(final_response_path),
            "report_json": str(audit_dir / "audit_report.json"),
            "report_md": str(audit_dir / "audit_report.md"),
        },
    }

    (audit_dir / "audit_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (audit_dir / "audit_report.md").write_text(render_audit_markdown(report), encoding="utf-8")
    try:
        index_runs.rebuild_index(AUDIT_ROOT)
    except Exception as exc:
        print(f"[dispatch][WARN] Could not rebuild audit_logs/INDEX.md: {exc}", file=sys.stderr)

    print("\n" + "=" * 72)
    print(f"DISPATCH COMPLETE — STATUS: {overall_status}")
    print("=" * 72)
    print(f"Run ID        : {run_id} (mode={task_mode}, report={report_status})")
    print(
        f"Latency       : {latency_s:.2f}s (exit={exit_code}, turns={parsed.get('num_turns', '?')}, "
        f"tools={parsed.get('tool_calls', 0)}, cache_hit={parsed.get('cache_hit_pct', 0)}%)"
    )
    print(f"Changed files : {len(changed_files)} -> {', '.join(changed_files) if changed_files else '(none)'}")
    print(f"Diff stats    : +{added_lines} / -{removed_lines} ({diff_path})")
    if forbidden_touched:
        print(f"HYGIENE ALERT : Forbidden files touched: {', '.join(forbidden_touched)}")
    if read_only_violation:
        print("HYGIENE ALERT : Read-only review task modified workspace files!")
    if test_count_shrunk:
        print(f"HYGIENE ALERT : Test declarations shrank ({tests_before} -> {tests_after})!")
    if test_info["ran"]:
        print(
            f"Test result   : exit={test_info['exit_code']} ({test_info['runner']}, "
            f"{test_info['duration_seconds']:.2f}s) -> {test_output_path}"
        )
    print(f"Transcript    : {transcript_path} (qwen4-worker watch --run {run_id} --all --no-follow)")
    print(f"Audit report  : {audit_dir / 'audit_report.md'}")
    print(f"Run index     : {AUDIT_ROOT / 'INDEX.md'}")
    print("=" * 72)
    print("SUPERVISOR ACTION REQUIRED: Inspect audit_report.md and changes.diff (see docs/CHECK.md).")

    if is_error:
        return 1
    if hygiene_failed:
        return 4
    if tests_failed:
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
