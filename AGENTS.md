# AGENTS.md — Supervisor-Worker Orchestration Handbook

This repository implements a **Local-to-Colab Hybrid AI Coding Orchestrator** using a **Supervisor -> Worker** architecture:

```text
Supervisor Agent (Host: Antigravity CLI / Claude Code CLI / OpenCode CLI)
   │  1. Plans architecture & writes a detailed English work order
   │  2. Dispatches via: python3 ./scripts/dispatch.py ...
   ▼
Persistent Rootless Podman Worker (`qwen4-claude-worker`, `--userns=keep-id`)
   │  (or one per-workdir container: `qwen4-claude-worker-<slug>` via `workspace add`)
   │  Claude Code CLI (`claude --bare -p --output-format json`)
   │  Executes edits, refactoring, boilerplate, and tests inside `/workspace`
   ▼  HTTPS + Bearer/x-api-key auth (Cloudflare Tunnel)
Google Colab Inference Stack (Quantized `Qwen/Qwen4-35B-A3B`)
   │  Authenticated Edge Proxy -> Native Anthropic `/v1/messages` (llama-server / vLLM)
   ▼
Automated Audit Bundle (`audit_logs/<run_id>/`)
   │  Supervisor MUST audit `audit_report.md`, `changes.diff`, and `test_output.txt`
```

---

## 1. Pre-Flight Health Check (Always Run First)

Before delegating implementation tasks, verify both the local Podman worker and the remote Colab Qwen 4 endpoint:

```bash
./scripts/worker.sh health
# Or: make health
```

- If the Podman worker container is not running: `./scripts/worker.sh up`
- If `.env` was recently updated with a new Colab tunnel URL or API key: `./scripts/worker.sh restart`
- If Colab `/health` fails: confirm the Colab notebook (`colab/qwen4_colab_server.ipynb`) is running and `.env` has the latest `COLAB_API_BASE_URL` and `COLAB_API_KEY`.

---

## 2. Division of Responsibility

| Role | Agent | Responsibilities |
| :--- | :--- | :--- |
| **Supervisor** | **You** (Antigravity CLI, Claude Code CLI, or OpenCode CLI on host) | Understand user goals, inspect architecture, break work into crisp scoped tasks, write strict **English** work orders, dispatch to Worker, audit diffs/tests, accept or issue targeted English revisions. |
| **Worker** | **Claude Code CLI inside Podman** backed by **Colab Qwen 4** | Heavy file creation/editing, boilerplate, refactoring, unit test writing, and running verification commands inside `/workspace`. |

---

## 3. Strict English Rule (Mandatory & Enforced)

Every prompt, work order, acceptance criterion, and revision instruction sent to the Worker **MUST be written in clear, precise, unambiguous English** — even if the end user communicates with the Supervisor in another language.

- `scripts/dispatch.py` actively validates English prose (outside fenced code blocks and file paths) and rejects non-English or vague prompts with exit code `2`.
- Use `templates/work_order.en.md` as the blueprint for high-precision work orders. Always specify:
  1. **Objective** (exact outcome)
  2. **Target Scope & Files** (exact relative paths to create/modify and out-of-scope boundaries)
  3. **Detailed Specification** (signatures, types, error handling, edge cases, constraints)
  4. **Verification & Acceptance Criteria** (exact test commands and expected assertions)

---

## 4. How to Dispatch a Work Order

### Inline English work order
```bash
python3 ./scripts/dispatch.py \
  --task-name "implement-parser" \
  --workdir "sandbox/my_feature" \
  --test-cmd "pytest -q" \
  --task "Create parser.py implementing parse_records(text: str) -> list[dict] with strict validation, plus comprehensive unit tests in test_parser.py, and run pytest -q to confirm all tests pass."
```

### Independent per-workdir containers (recommended for concurrent agents)

`dispatch` is isolated by default: it auto-registers the current git worktree (or cwd) and
uses its own container. Do not use `attach` to switch a container while another agent is
working. `--shared` is the explicit legacy opt-in for the single default container.

```bash
# Normal case: no registration/attach needed
qwen4-worker dispatch --task-name "implement-feature" --task "..."

# Optional explicit workspace name
qwen4-worker workspace add agent-a /absolute/path/to/worktree-a
qwen4-worker workspace list
ROOT=$(git rev-parse --show-toplevel 2>/dev/null || pwd -P)
qwen4-worker workspace add <agent-name> "$ROOT"
qwen4-worker workspace resolve <agent-name>

qwen4-worker dispatch --workspace agent-a \
  --task-name "implement-feature" \
  --test-cmd "pytest -q" \
  --task "C1. ... C2. ... End with REPORT COMPLETE."
```

`parallel` accepts a global `--workspace NAME` or a per-task `workspace:` field in the batch
YAML. The default Colab endpoint is shared; concurrency is bounded by its `parallel` slots.
Remove a finished workspace with `qwen4-worker workspace remove NAME --stop`.

### From a structured English work-order file (recommended for complex tasks)
```bash
python3 ./scripts/dispatch.py \
  --task-name "refactor-module" \
  --workdir "." \
  --test-cmd "pytest -q tests" \
  --task-file path/to/work_order.en.md
```

### Parallel multi-worker batch (disjoint dirs or isolated git worktrees)
```bash
qwen4-worker parallel --spec templates/parallel_batch.yaml --max-workers 2 --worktrees
# After auditing and merging worktree branches:
qwen4-worker clean-worktrees
```

### Targeted revision order after audit
```bash
python3 ./scripts/dispatch.py \
  --task-name "fix-edge-case" \
  --revision-of "<previous_run_id>" \
  --workdir "sandbox/my_feature" \
  --test-cmd "pytest -q" \
  --task "Fix the empty-input handling bug in parser.py line 42 so empty strings return [] instead of raising ValueError, add a regression test in test_parser.py, and verify pytest -q passes."
```

---

## 5. Mandatory Supervisor Final Audit Gate (`docs/CHECK.md` & `docs/RUBRIC.md`)

**NEVER blindly accept Worker output. Scripts—not models—produce every number.** After every `dispatch.py` run, inspect the generated audit bundle under `audit_logs/<run_id>/` (and the cumulative run table at `audit_logs/INDEX.md`):

1. Read `audit_logs/<run_id>/audit_report.md` (measured exit code, `REPORT COMPLETE` status, `tests_before -> tests_after` anti-shrinking check, forbidden-file check, read-only check, tool calls, cache hit %, latency).
2. Read `audit_logs/<run_id>/changes.diff` line-by-line and spot-check `transcript.jsonl` via `qwen4-worker watch --run <run_id> --all --no-follow`.
3. Read `audit_logs/<run_id>/test_output.txt` to confirm all acceptance tests passed and zero tests were deleted or skipped.
4. *(Optional for major tasks)* Write `audit_logs/<run_id>/score.json` following `docs/RUBRIC.md` and run `qwen4-worker score <run_id>` to validate findings against measured checks and generate `evaluation.md`.
5. **Gate Decision (`TRUSTED` / `TRUSTED WITH NOTES` / `NOT TRUSTED`):**
   - **ACCEPT:** Report verified changes and test evidence concisely to the user.
   - **REVISE:** Issue a targeted, unanchored English revision order via `dispatch.py --revision-of <run_id>` detailing the exact defects to fix.

---

## 6. Security & Operational Rules

- **Never** commit `.env`, API keys, OAuth tokens, or `audit_logs/` to git.
- **Never** print or expose `COLAB_API_KEY` in prompts, logs, or summaries.
- **Never** invoke `scripts/dispatch.py` from inside the worker container (Workers run with `claude --bare` to prevent recursion).
- GPU profiles are centralized in `config/profiles.yaml` (`free-t4-16gb`, `pro-l4-24gb`, `pro-a100-40gb`, `ultra-a100-80gb`).
