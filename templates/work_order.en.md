# Work Order (Strict English Only)

## Objective
Clearly state the exact software engineering goal in 1-3 unambiguous English sentences.

## Target Scope & Files
- Working directory (relative to `/workspace`): `<subdir>`
- Files to create:
  - `<path/to/new_file.py>`
- Files to modify:
  - `<path/to/existing_file.py>`
- Files strictly out of scope (DO NOT touch):
  - `<path/to/protected_file>`

## Detailed Specification & Constraints
1. Exact function/class signatures, types, edge cases, and error handling requirements.
2. Coding standards (e.g., Python 3.11+ type hints, stdlib-only or specific dependencies, pure functions).
3. Security and boundary constraints.

## Verification & Acceptance Criteria
- Write unit tests covering normal paths and edge cases in `<path/to/test_file.py>`.
- Run `<exact test command, e.g., pytest -q sandbox/my_feature>` and confirm all tests pass with exit code 0.
- Provide a concise English summary of changed files and test results.
