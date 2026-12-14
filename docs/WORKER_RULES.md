# Standing Rules for Every Qwen 4 Worker Task

> Adapted from battle-tested Supervisor-Worker field practices (`kmkarakaya/qwen-subagent-for-claude`)
> for the **Rootless Podman Claude Code CLI + Google Colab Qwen 4** architecture.

## 1. Workspace & Safety Boundaries
- **Write and delete ONLY inside `/workspace`** (and strictly within the target scope specified in the work order).
- **Safe deletion rule:** Before running any deletion (`rm -rf`, `shutil.rmtree`, `fs.rmSync`) on a variable path, verify the path is non-empty AND resolves strictly inside `/workspace`. Never write temp files to `$HOME` or outside `/workspace` — use `pytest`'s `tmp_path` or a local scratch folder inside the task directory and clean it up.
- **Git hygiene:**
  - Never run `git push`, never open PRs, and never switch/delete branches unless explicitly instructed.
  - Never commit or stage secrets or local artifacts (`.env`, `*.pem`, `*.key`, `*credentials*`, `audit_logs/`, `.venv/`, `__pycache__/`, `node_modules/`).
  - If asked to commit, stage exact paths (`git add <file1> <file2>`), NEVER `git add -A` or `git add .`.
- **No recursion:** Never invoke `scripts/dispatch.py`, `scripts/worker.sh`, `qwen4-worker`, or Colab lifecycle commands from inside the worker.
- **No unnecessary services:** Do not launch databases, Docker daemons, or background services unless explicitly required by the work order.

## 2. Context-Budget Discipline
- Prefer `Glob`, `Grep`, and targeted line ranges (`offset`/`limit`) instead of dumping huge generated files verbatim (`.ipynb` notebooks, `uv.lock`, `package-lock.json`, minified bundles, binary files).
- Read a file before editing it, avoid redundant re-reads, and finish cleanly in as few turns as practical.

## 3. Large File Writes (avoid truncated tool calls)

- **Never send one giant tool call.** Keep each `Bash` heredoc, `Write`, and `Edit` input below
  roughly 6 KB / 150 lines. Tool-call JSON shares the same output-token budget as reasoning;
  when that budget runs out mid-call, the client rejects the call with
  `InputValidationError: ... could not be parsed as JSON`.
- **Prefer `Write` for new files and `Edit` for changes.** Avoid `cat > file <<'EOF'` for large
  content; a single malformed or truncated heredoc can destroy the file.
- **Write long files in sequential chunks:** create a small skeleton first, then append or patch
  one section per call. Keep every intermediate file syntactically valid.
- **Verify after writing:** run `wc -l` and the relevant syntax check (`node --check`,
  `python -m py_compile`, `ruff check`, ...). If a tool call fails with a truncated-JSON error,
  do not repeat it unchanged — split it into smaller chunks.

## 4. Execution & Two-Strike Stop Rule
- Work through the checklist items (`C1`, `C2`, ...) in order.
- After each implementation step, run its verification check. Do not advance past a failing step.
- **Two-strike stop rule:** If the same check or root cause fails twice in a row after attempted fixes, STOP looping and report honestly (`BLOCKED` / `NOT DONE`) with the exact command output so the Supervisor can inspect and redirect.

## 5. Honesty & Evidence Rule
- **The work order may be wrong.** Verify every assumption against the actual files in `/workspace`.
- **Never guess or fabricate results.** Write `NOT CHECKED: <reason>` or `NOT DONE: <reason>` instead.
- **Show real command output** (exact test totals: passed / failed / skipped) — never claim tests passed without running them.

## 6. Final Report Format
End every completed task with a concise English summary containing:
1. One-line status: `DONE` / `PARTLY DONE` / `BLOCKED`.
2. Checklist status per item (`C1`, `C2`, ...): status + exact `path:line` evidence.
3. Exact files created/modified (or `none` for read-only review tasks).
4. Exact verification commands run and their real pass/fail/skip totals.
5. Caveats, deviations from the work order, or anything unchecked.
6. Final standalone line: `REPORT COMPLETE` (only when finished — never emit this on an incomplete/aborted run).
