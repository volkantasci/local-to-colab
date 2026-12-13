# Work Order (Strict English Only)

> **Supervisor Authoring Rules (Anti-Anchoring & Clarity):**
> - Use atomic numbered checklist items (`**C1.**`, `**C2.**`, `**C3.**`) so the Worker and Final Audit Gate verify 1-to-1 completion.
> - Ask open verification questions — avoid anchoring the Worker with an assumed answer you want echoed back.
> - Exclude large generated/lock files (`.ipynb`, `uv.lock`, `package-lock.json`, `node_modules/`, binaries) from broad inspections.

## Objective
Clearly state the exact software engineering goal in 1–3 unambiguous English sentences.

## Target Scope & Boundaries
- Mode: `code` (or `review` for strict read-only analysis)
- Working directory (relative to `/workspace`): `<subdir>`
- Files to create:
  - `<path/to/new_file.py>`
- Files to modify:
  - `<path/to/existing_file.py>`
- Strictly out of scope (DO NOT touch or read verbatim):
  - `<path/to/protected_or_generated_file>`

## Atomic Checklist & Specification
- **C1.** Exact function/class signatures, types, edge cases, and error handling requirements.
- **C2.** Secondary module, CLI integration, or refactoring step with explicit constraints.
- **C3.** Unit tests in `<path/to/test_file.py>` covering normal paths, boundaries, and error cases.

## Verification & Acceptance Criteria
- Run `<exact test command, e.g., pytest -v sandbox/my_feature>` and report real pass/fail/skip totals.
- Do not delete, skip, or weaken existing tests.
- Follow `docs/WORKER_RULES.md` (safe deletions only inside `/workspace`, two-strike stop rule, no guessing).
- End your final summary with `REPORT COMPLETE`.
