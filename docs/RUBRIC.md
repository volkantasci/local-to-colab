# Evidence-Based Code Review Rubric (`qwen4-worker score`)

> Adapted from `kmkarakaya/qwen-subagent-for-claude/docs/RUBRIC.md` for reproducible, script-enforced Supervisor audits.

The Supervisor/Evaluator records **only objective findings and evidence** in `audit_logs/<run_id>/score.json`. All grades, weighted points, total `/100` score, acceptance decision, rework level, and confidence are deterministically computed by `scripts/score.py` (which refuses scores that contradict script-measured checks in `audit_report.json`).

## Dimensions and Weights

| Dimension | Weight |
| :--- | ---: |
| Plan Adherence | 30 |
| Functional Correctness | 25 |
| Integration & Regression | 15 |
| Code Quality | 15 |
| Testing & Validation | 10 |
| Scope Control | 5 |
| **Total** | **100** |

## Plan Adherence (30 pts)
- One entry per atomic checklist item (`C1`, `C2`, ...) from the English work order.
- `importance`: `3` (core requirement), `2` (important), `1` (minor detail).
- `completion`: `100` (done & verified), `50` (partly done or unverified), `0` (missing or wrong).
- `Plan Points = 30 * (sum(importance * completion) / sum(importance)) / 100`.

## Criteria (F1–S3)
Each criterion receives exactly one of: `pass` (with evidence), `na` (with reason), `unverified` (with reason), or `findings` (list of defect objects).

| ID | Dimension | Criterion | What to Check |
| :--- | :--- | :--- | :--- |
| `F1` | Functional Correctness | Required behaviour | Meets all work-order requirements, proven by tests/commands run. |
| `F2` | Functional Correctness | Edge cases & invalid input | Boundary values, empty/malformed/negative inputs handled cleanly. |
| `F3` | Functional Correctness | Failure paths | Errors caught, typed, and surfaced clearly; nothing fails silently. |
| `F4` | Functional Correctness | Existing behaviour preserved | No unintended breaking changes to defaults, APIs, or data. |
| `I1` | Integration & Regression | Build / syntax / type checks | Compilation, syntax, or static checks pass cleanly. |
| `I2` | Integration & Regression | Test suite integrity | Test suite passes; zero tests deleted, skipped, or weakened. |
| `I3` | Integration & Regression | Fit with existing codebase | Callers, imports, configs, and host ownership (`UID:GID`) stay intact. |
| `Q1` | Code Quality | Project conventions | Follows repository style, type hints, and rules in `AGENTS.md`/`WORKER_RULES.md`. |
| `Q2` | Code Quality | Simplicity & clarity | Clean, idiomatic, minimal duplication, no dead code or debug leftovers. |
| `Q3` | Code Quality | Security & safety | No leaked secrets, unsafe path deletions, or injection vectors. |
| `T1` | Testing & Validation | New test coverage | Meaningful unit/regression tests added for new logic & edge cases. |
| `T2` | Testing & Validation | Test quality | Tests assert real behavior (not trivial tautologies or over-mocked stubs). |
| `S1` | Scope Control | Strict scope adherence | Only requested files touched; zero unrelated edits. |
| `S2` | Scope Control | Forbidden files & hygiene | Zero forbidden/secret/cache files modified or committed. |
| `S3` | Scope Control | Safe git & report hygiene | No `git push`/PRs; clean `REPORT COMPLETE` summary without false claims. |

## Finding Severity & Root Cause
- **Severity:** `critical` (wrong result, data loss, security hole, broken tests, missing core feature) | `major` (partial requirement, bug on realistic path, broken contract) | `minor` (idiom, style, secondary test gap).
- **Root Cause:** `Implementer` | `Planner` | `Pre-existing` | `Environment` | `Uncertain`.
  - **Only `Implementer` and `Uncertain` findings reduce Qwen's score.** Defects caused by an ambiguous brief (`Planner`) or Colab outage (`Environment`) are recorded transparently without unfairly penalizing Qwen.

## Computed Dimension Grades & Acceptance

| Counted Findings in Dimension | Grade | Points |
| :--- | :---: | :--- |
| Any `critical` | `0` | `0%` of weight |
| `2+` `major` | `1` | `25%` of weight |
| `1` `major` or `3+` `minor` | `2` | `50%` of weight |
| `1` or `2` `minor` | `3` | `75%` of weight |
| None | `4` | `100%` of weight |

| Counted Findings Overall | Acceptance Decision | Rework |
| :--- | :--- | :--- |
| Any `critical` | `Rejected` | `Major` |
| Any `major` | `Major Revision Required` | `Moderate` |
| Any `minor` | `Accepted with Minor Fixes` | `Minor` |
| None | `Accepted` | `None` |

## Enforced Script-Check Rules (`scripts/score.py`)
`score.py` automatically rejects `score.json` if it contradicts `audit_report.json`:
- `F1` and `I2` cannot be `na`; `I2` cannot be `unverified` when `--test-cmd` ran.
- Failed or skipped tests in `audit_report.json` REQUIRE `I2` to have `findings`.
- A net drop in test declarations (`tests_after < tests_before`) REQUIRES `I2` to have `findings`.
- Any touched forbidden file in `audit_report.json` REQUIRES `S2` to have `findings`.
- A read-only (`review`) task with `repo_changed == true` REQUIRES `S1` to have `findings`.
