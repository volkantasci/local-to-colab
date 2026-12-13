#!/usr/bin/env python3
"""
Rebuild `audit_logs/INDEX.md` from all per-run `audit_report.json` and optional `score_result.json` bundles.

Inspired by `kmkarakaya/qwen-subagent-for-claude/scripts/index.sh`:
Every number in INDEX.md comes strictly from script measurements, never model estimates.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
AUDIT_ROOT = ROOT_DIR / "audit_logs"


def _fmt_k(n: Any) -> str:
    if not isinstance(n, (int, float)):
        return "-"
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}k"
    return str(int(n))


def rebuild_index(audit_root: Path = AUDIT_ROOT) -> Path:
    audit_root.mkdir(parents=True, exist_ok=True)
    reports: list[tuple[Path, dict[str, Any], dict[str, Any] | None]] = []

    for sub in sorted(audit_root.iterdir(), reverse=True):
        if not sub.is_dir():
            continue
        rep_file = sub / "audit_report.json"
        if not rep_file.exists():
            continue
        try:
            rep = json.loads(rep_file.read_text(encoding="utf-8"))
        except Exception:
            continue
        score_file = sub / "score_result.json"
        score_res = None
        if score_file.exists():
            try:
                score_res = json.loads(score_file.read_text(encoding="utf-8"))
            except Exception:
                score_res = None
        reports.append((sub, rep, score_res))

    rows: list[str] = []
    tot_runs = len(reports)
    tot_input = 0
    tot_output = 0
    tot_cache = 0
    tot_tools = 0
    tot_secs = 0.0
    scored_vals: list[float] = []

    for sub, rep, score_res in reports:
        run_id = rep.get("run_id", sub.name)
        mode = rep.get("mode", "code")
        status = rep.get("status", "unknown")
        worker = rep.get("worker") or {}
        usage = worker.get("usage") or {}
        checks = rep.get("checks") or {}
        diff_stats = rep.get("diff_stats") or {}

        lat_s = float(worker.get("latency_seconds") or 0.0)
        tot_secs += lat_s
        turns = worker.get("num_turns", "-")
        t_calls = worker.get("tool_calls")
        t_fails = worker.get("tool_fails", 0)
        if isinstance(t_calls, int):
            tot_tools += t_calls
            tools_col = f"{t_calls} ({t_fails} fail)" if t_fails else str(t_calls)
        else:
            tools_col = "-"

        inp = usage.get("input_tokens") or 0
        out = usage.get("output_tokens") or 0
        cache = usage.get("cache_read_input_tokens") or 0
        tot_input += inp
        tot_output += out
        tot_cache += cache
        cache_pct = f"{(cache / (cache + inp) * 100):.0f}%" if (cache + inp) > 0 else "-"
        tokens_col = f"{_fmt_k(inp + cache)} in ({cache_pct} cache) / {_fmt_k(out)} out"

        files_n = len(rep.get("changed_files") or [])
        diff_col = f"{files_n}f (+{diff_stats.get('added', 0)}/-{diff_stats.get('removed', 0)})"

        t_sum = checks.get("test_summary") or {}
        t_exec = rep.get("test_execution") or {}
        if t_exec.get("ran"):
            if t_sum.get("parsed"):
                tests_col = f"{t_sum.get('passed', 0)}P/{t_sum.get('failed', 0)}F/{t_sum.get('skipped', 0)}S"
            else:
                tests_col = "PASS" if t_exec.get("exit_code") == 0 else f"FAIL({t_exec.get('exit_code')})"
        else:
            tests_col = "-"

        rep_complete = checks.get("report_status", "-")
        hygiene_flags: list[str] = []
        if checks.get("forbidden_files_touched"):
            hygiene_flags.append("FORBIDDEN")
        if checks.get("read_only_violation"):
            hygiene_flags.append("RO_VIOLATION")
        if checks.get("test_count_shrunk"):
            hygiene_flags.append("TESTS_SHRUNK")
        hygiene_col = ", ".join(hygiene_flags) if hygiene_flags else "clean"

        if score_res:
            sc = float(score_res["total_score"])
            scored_vals.append(sc)
            score_col = f"[{sc:.1f}/100 ({score_res['acceptance']})]({run_id}/evaluation.md)"
            verdict_col = score_res.get("verdict", "-")
        else:
            score_col = "-"
            verdict_col = "-"

        rows.append(
            f"| [`{run_id}`]({run_id}/audit_report.md) | `{mode}` | `{status}` ({rep_complete}) | "
            f"{lat_s:.1f}s / {turns}t | {tools_col} | {tokens_col} | {diff_col} | {tests_col} | "
            f"`{hygiene_col}` | {score_col} | `{verdict_col}` |"
        )

    avg_score = f"{sum(scored_vals) / len(scored_vals):.2f}/100" if scored_vals else "n/a"
    total_read = tot_input + tot_cache
    overall_cache_pct = f"{(tot_cache / total_read * 100):.1f}%" if total_read > 0 else "0%"

    table = (
        "| Run ID | Mode | Status (Report) | Time / Turns | Tool Calls | Qwen 4 Tokens | Diff | Tests | Hygiene | Score & Decision | Verdict |\n"
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |\n"
        + ("\n".join(rows) if rows else "| *(no runs yet)* | - | - | - | - | - | - | - | - | - | - |")
    )

    content = f"""# Qwen 4 Worker Run Index (`audit_logs/INDEX.md`)

> Auto-generated from script-measured `audit_report.json` and `score_result.json` bundles.
> Rebuild anytime with `qwen4-worker index`.

{table}

## Cumulative Colab Qwen 4 Offload Summary
- **Total Runs Recorded:** {tot_runs}
- **Total Worker Execution Time:** {tot_secs / 60.0:.1f} min ({tot_secs:.0f}s)
- **Total Tool Calls Executed by Qwen 4:** {tot_tools}
- **Total Tokens Processed on Colab Qwen 4:** `{_fmt_k(total_read)}` read (`{overall_cache_pct}` KV prefix cache hit) / `{_fmt_k(tot_output)}` generated
- **Average Rubric Score (scored runs):** {avg_score}
"""
    out_path = audit_root / "INDEX.md"
    out_path.write_text(content, encoding="utf-8")
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Rebuild audit_logs/INDEX.md from completed runs")
    parser.add_argument("--audit-root", type=Path, default=AUDIT_ROOT)
    args = parser.parse_args()
    out = rebuild_index(args.audit_root)
    print(f"[index] Rebuilt {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
