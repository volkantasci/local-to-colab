# Supervisor / Independent Checker Verification Protocol

> Inspired by `kmkarakaya/qwen-subagent-for-claude/docs/CHECK.md` — adapted for `audit_logs/<run_id>/`.

When auditing a completed Qwen 4 worker run (`audit_logs/<run_id>/`), be **strictly independent**: do NOT assume the Worker's final summary, the original work order, or previous assumptions are accurate.

## Golden Rule: Scripts Produce Every Number
Never manually invent or sum test totals, diff line counts, weighted scores, grades, or acceptance decisions. Let `dispatch.py` and `qwen4-worker score <run_id>` compute every number and enforce consistency with measured checks.

## Step-by-Step Audit Procedure

1. **Inspect Script-Measured Audit Bundle (`audit_logs/<run_id>/`):**
   - `audit_report.md` & `audit_report.json` (measured exit code, `report_complete`, `repo_changed`, `forbidden_files_touched`, `tests_before` -> `tests_after`, `test_summary`, `tool_calls`, `tool_fails`, `cache_hit_pct`).
   - `changes.diff` — read **every changed line** across tracked AND untracked/sandbox files.
   - `test_output.txt` — verify raw verification command stdout/stderr.
   - `transcript.jsonl` (or `qwen4-worker watch --run <run_id> --all`) — verify the Worker actually inspected files and ran commands it claimed to run.

2. **Verify Claims Against Evidence:**
   - Check every `path:line` citation and every checklist item (`C1`, `C2`, ...) against the actual repository state.
   - Confirm read-only (`--mode review`) tasks have `repo_changed == false`.
   - Confirm code tasks did NOT delete, skip, or weaken existing tests (`tests_after >= tests_before` and `tests_failed == 0`).
   - Confirm zero forbidden files (`.env`, secrets, keys, `audit_logs/`, caches) were modified or staged.

3. **Issue a Trust Verdict (one exact line):**
   - `TRUSTED` — Worker's report matches measured code, diff, tests, and transcript.
   - `TRUSTED WITH NOTES` — Report is accurate with only minor nits.
   - `NOT TRUSTED` — One or more claims in the Worker's report contradict actual code, diff, or test output.

4. **Deterministic Scoring (Recommended for Non-Trivial Code Tasks):**
   Write `audit_logs/<run_id>/score.json` following [RUBRIC.md](./RUBRIC.md):
   ```json
   {
     "implementer": "qwen4-35b-a3b",
     "evaluator": "supervisor",
     "verdict": "TRUSTED",
     "plan": [
       {"id": "C1", "item": "Core implementation", "importance": 3, "completion": 100, "evidence": "path/file.py:12-80"}
     ],
     "criteria": {
       "F1": {"pass": "Verified by pytest output in test_output.txt (28 passed)"},
       "F2": {"findings": [{"severity": "minor", "root_cause": "Implementer", "where": "path/file.py:42", "what": "Missing edge case", "fix": "Add check"}]}
     },
     "planner_assessment": "Brief was clear and unanchored.",
     "overall": "Clean implementation with minor edge case.",
     "limitations": "None."
   }
   ```
   Then run:
   ```bash
   qwen4-worker score <run_id>
   ```
   `score.py` validates `score.json` against `audit_report.json` (refusing contradictions), writes `audit_logs/<run_id>/evaluation.md`, and updates `audit_logs/INDEX.md`.

5. **Final Gate Decision:**
   - **ACCEPT:** Report verified evidence concisely to the user (in the user's language).
   - **REVISE:** Issue a targeted, unanchored English revision order via `qwen4-worker dispatch --revision-of <run_id> ...`.
