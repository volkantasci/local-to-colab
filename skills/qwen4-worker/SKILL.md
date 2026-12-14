---
name: qwen4-worker
description: >-
  Delegate heavy coding, refactoring, boilerplate, and unit test implementation from any
  project directory to the persistent rootless Podman Claude Code CLI worker(s) backed by
  quantized Qwen 4 on Google Colab using the `qwen4-worker` CLI. Use whenever the user asks
  to use the Qwen 4 worker, offload implementation to Colab/Podman sub-agent(s), run parallel
  Qwen 4 coding workers, run independent per-workdir/worktree worker containers with
  `workspace add` + `dispatch --workspace`, or manage the Colab Qwen 4 GPU server
  (`up`, `down`, `guard`, `attach`, `health`).
---

# Skill: Qwen 4 Supervisor-Worker Orchestrator (`qwen4-worker`)

You are the **Supervisor Agent** running on the host (Antigravity CLI, Claude Code CLI, or OpenCode CLI). Your role is to plan architecture, write strict **English** work orders, delegate implementation to the Podman Claude Code CLI worker(s) powered by Colab `Qwen/Qwen4-35B-A3B`, and rigorously audit every generated diff and test run before accepting.

## 1. Pre-Flight & Project Attachment (Works from ANY Directory)

Before dispatching tasks in the current project:

```bash
# 1. Check currently attached workspace and endpoint health
qwen4-worker health

# 2. Dispatch is isolated by default: the current git worktree is auto-registered and gets its
#    own container. Do NOT attach to switch containers while other agents work.
#    `--shared` is the explicit legacy opt-in for the single default container.
#    (Only for legacy shared mode: qwen4-worker attach .)

# 3. If Colab Qwen 4 is not running yet (ask/inform the user first since GPU uses compute units):
qwen4-worker up --here
#    CLI overrides `.env` on the fly (--profile, --gpu, --quant, --ctx-size, --reasoning, --spec-mode dflash2|mtp|off, --dflash2, --vision, --n-cpu-moe, --moe-cache-mib, --save):
#    qwen4-worker up --here --profile ultra-a100-80gb --dflash2 --vision --save
#    qwen4-worker up --here --profile free-t4-16gb --quant UD-IQ4_XS --n-cpu-moe 40 --moe-cache-mib 9216
#    (`--dflash2` loads Unsloth's 395M DFlash2 block-diffusion drafter; `--vision` loads mmproj-F16.gguf with auto CPU offload on L4/T4.)
#    Transient HTTP 503 GPU capacity errors automatically retry with bounded backoff (--provision-retries 5 --provision-wait 20).
#    Interactive Terminal UI / config inspection:
#    qwen4-worker tui             # keyboard-first TUI (j/k, Enter, s/a/u/d/g/?/q; --classic for old UI)
#    TUI `a` / `config apply`: live reasoning_effort low/high/xhigh is injected per request;
#    `off` uses thinking removal because the Qwen4 template rejects reasoning_effort=off.
#    qwen4-worker config show     # inspect effective config + VRAM estimate
```

## 2. Strict English Rule (Mandatory & Enforced)

Every prompt, work order, acceptance criterion, and revision order sent to `qwen4-worker dispatch` or `qwen4-worker parallel` **MUST be written in clear, precise, unambiguous English** — even if the user converses with you in another language.

**Language policy:** this SKILL file, its examples, and all CLI-facing documentation are maintained in English. Only the Supervisor's final user-facing summary may be written in the user's language.

Always include:
1. **Objective** (exact deliverable — avoid anchoring the Worker with assumed answers; ask open verification questions)
2. **Target Scope & Files** (exact relative paths + out-of-scope boundaries; pass `--read-only` for pure reviews; exclude generated/bulky files such as `.ipynb`, `uv.lock`, `package-lock.json`, `node_modules/`, and binaries)
3. **Atomic Checklist (`C1.`, `C2.`, `C3.`) & Specification** (signatures, types, error handling, edge cases)
4. **Verification & Acceptance Criteria** (exact test command; Worker follows `docs/WORKER_RULES.md`, two-strike stop rule, and ends with `REPORT COMPLETE`)

**Large-file tasks:** instruct the Worker to write long files in chunks (roughly <=150 lines and
<=6 KB per tool call; `Write` skeleton first, then `Edit`/append sections). Tool-call JSON shares
the output-token budget with reasoning, so one oversized heredoc can be cut off mid-string and
fail with `InputValidationError: ... could not be parsed as JSON`. Treat that as a truncated tool
call, not as a code or test failure. `WORKER_MAX_OUTPUT_TOKENS` defaults to 16384; `high`
reasoning consumes part of that budget, so chunked writes remain mandatory for large files.

## 3. Dispatching & Watching Live

```bash
qwen4-worker dispatch \
  --task-name "implement-feature" \
  --test-cmd "pytest -q" \
  --task "C1. Create module.py implementing ... C2. Add pytest tests in test_module.py and run pytest -q."

# For repos whose host .venv symlinks to host Python (run verification on the host instead of container):
qwen4-worker dispatch \
  --task-name "fix-feature" \
  --host-test-cmd ".venv/bin/ruff check . && .venv/bin/pytest -q" \
  --task "..."
# (Equivalent form: --test-cmd ".venv/bin/pytest -q" --test-on-host)

# For strict read-only codebase audits (flags any accidental file edit):
qwen4-worker dispatch --read-only --task-name "audit-arch" --task "..."

# Using the host OpenCode harness (native skills, host .venv, Playwright MCP, multimodal vision — no container):
qwen4-worker dispatch \
  --harness opencode \
  --task-name "ui-polish" \
  --test-cmd ".venv/bin/pytest -q" \
  --task "C1. Inspect the page via Playwright MCP ... End with REPORT COMPLETE."

# Watch Qwen 4 live in another terminal (read-only; Ctrl+C stops watch only):
qwen4-worker watch --all          # single newest/active run
qwen4-worker watch --multi --all  # every concurrent parallel/batch agent, color-coded
qwen4-worker watch --list         # list active runs only
```

- Use `--task-file path/to/work_order.en.md` for long structured work orders.
- `--auto-attach` is legacy shared-mode behavior; normal `dispatch` auto-isolates the current worktree. Use `--shared` only when you deliberately want the single default container.
- **Host vs. Container verification:** `--test-cmd` runs inside the container (which ships `python3`, `pytest`, `ruff`, `pyyaml`, `uv`, `bubblewrap`, `socat`). When a target repo's `.venv/bin/python` symlinks to a host-only interpreter, pass `--host-test-cmd "<cmd>"` (or `--test-cmd "<cmd>" --test-on-host`) so verification executes on the host in `<WORKSPACE_DIR>/<workdir>`.
- **Sandbox policy (`--sandbox-mode` / `WORKER_SANDBOX_MODE`):** Defaults to `container` — rootless Podman (`--userns=keep-id`) is the isolation boundary and explicitly overrides project `.claude/settings.local.json` `sandbox.enabled` / `failIfUnavailable` because the Linux kernel blocks nested `bwrap --proc /proc` inside rootless containers. Pass `--sandbox-mode bwrap` only on runtimes that permit nested `/proc` mounts.
- `qwen4-worker health` pre-flights container tooling (`python3`, `pytest`, `ruff`, `pyyaml`), sandbox policy, fast Claude CLI startup in `/workspace`, and remote Colab `/health`.
- Audit bundles (`audit_report.md`, `changes.diff`, `transcript.jsonl`, `test_output.txt`) and the cumulative run table (`audit_logs/INDEX.md`) are saved under `/home/volkan/Projects/dev/local-to-colab/audit_logs/`.
- **Truncated tool-call symptom:** `InputValidationError: ... could not be parsed as JSON` means Qwen's
  tool-call JSON was cut off (usually a huge `Bash` heredoc or `Edit` under a tight output budget).
  Re-dispatch with an explicit chunked-write instruction; do not accept the run as a code failure.

## 4. Dispatching Multiple Parallel Workers

When a goal splits cleanly into independent modules/tasks (e.g. 2 slots on `pro-l4-24gb`, up to 4 on `ultra-a100-80gb`), write a YAML batch spec (`tasks:` list with `task_name`, `workdir`, `test_cmd` or `host_test_cmd`, optional `test_on_host: true`, `task`) and run:

```bash
# Without worktrees (when tasks edit disjoint directories):
qwen4-worker parallel --spec /tmp/batch.yaml --max-workers 2

# With isolated git worktrees (recommended for overlapping directories):
qwen4-worker parallel --spec /tmp/batch.yaml --max-workers 2 --worktrees

# Run all task test_cmd entries on the host (uses project host .venv):
qwen4-worker parallel --spec /tmp/batch.yaml --max-workers 2 --worktrees --test-on-host
```

After auditing and merging worktree branches, clean up with `qwen4-worker clean-worktrees`.

## 5. Mandatory Supervisor Final Audit Gate (`docs/CHECK.md` & `docs/RUBRIC.md`)

**NEVER blindly accept Worker output. Scripts—not models—produce every number.** After every `dispatch` or `parallel` run:
1. Read `audit_report.md` (script-measured status, `REPORT COMPLETE` marker, `tests_before -> tests_after`, forbidden-file check, read-only violation check, tool call count, cache hit %, latency).
2. Read `changes.diff` line-by-line and verify Worker claims against code & `transcript.jsonl` (`TRUSTED` / `TRUSTED WITH NOTES` / `NOT TRUSTED`).
3. Read `test_output.txt` (verify every acceptance test passed and zero tests were deleted/skipped).
4. *(For major code tasks)* Write `audit_logs/<run_id>/score.json` following `docs/RUBRIC.md` and run `qwen4-worker score <run_id>` to generate `evaluation.md` and update `audit_logs/INDEX.md`.
5. **Decision:**
   - **ACCEPT:** Report verified changes and test evidence concisely to the user.
   - **REVISE:** Issue a targeted, unanchored English revision order via `qwen4-worker dispatch --revision-of <run_id> ...`.

## 5c. Independent Workdirs / Worktrees (one container per project)

The default `qwen4-claude-worker` container has a single `/workspace` mount. **Do not use
`attach` to switch it while another agent is working** — attach restarts that container.
**Default behavior is isolated:** `dispatch` auto-registers the current git worktree (or cwd)
and starts its own `qwen4-claude-worker-auto-<slug>-<hash>` container with only that path
mounted. `workspace add` is only needed when you want an explicit, stable name; `--shared`
is the explicit legacy opt-in for the single default container.

Explicit naming is optional; the default auto workspace is enough for most agents. Every
workspace gets its own container and its own single mount:

```bash
# Default: no registration needed; dispatch auto-isolates the current worktree
qwen4-worker dispatch --task-name "implement-feature" --task "..."

# Optional explicit name (stable across checkouts)
qwen4-worker workspace add agent-a /home/volkan/Projects/dev/project-a
qwen4-worker workspace add agent-b /home/volkan/worktrees/project-b
qwen4-worker workspace list
qwen4-worker workspace resolve agent-a   # path<TAB>container

# Self-registration from the agent's current worktree:
ROOT=$(git rev-parse --show-toplevel 2>/dev/null || pwd -P)
qwen4-worker workspace add <agent-name> "$ROOT"
qwen4-worker workspace resolve <agent-name>

# Dispatch to that workspace; its container is started on demand if needed
qwen4-worker dispatch --workspace agent-a \
  --task-name "implement-feature" \
  --host-test-cmd ".venv/bin/pytest -q" \
  --task "C1. ... C2. ... Report real test totals and end with REPORT COMPLETE."

# Parallel batch: global workspace, or per-task `workspace:` in the YAML
qwen4-worker parallel --spec batch.yaml --workspace agent-a --max-workers 2
```

```yaml
tasks:
  - task_name: feature-a
    workspace: agent-a          # optional; otherwise global --workspace
    workdir: .
    test_cmd: ".venv/bin/pytest -q"
    task: "Implement ..."
  - task_name: feature-b
    workspace: agent-b
    workdir: .
    task: "Implement ..."
```

Rules:
- `--workspace NAME|auto` resolves `~/.config/qwen4-worker/workspaces.json`; `auto` (also the
  default when omitted) registers the current git worktree. The container is
  `qwen4-claude-worker-<slug>` and mounts only that workspace path.
- `--shared` is the explicit legacy exception: it uses the single `.env` `WORKSPACE_DIR`
  container and is not the default.
- Never mount a parent directory or `$HOME`; one workspace = one container = one mount.
- The shared Colab inference endpoint is unchanged. Concurrency is bounded by the Colab
  profile's `parallel` slots (2 on `pro-a100-40gb`); extra requests queue.
- Worktrees of the **same** repository can still use `parallel --worktrees` (with a single
  global workspace). Independent repos/worktrees should use per-task `workspace:` instead.
- `workspace add` is idempotent for the same name (updates its path/container registration);
  `workspace resolve` validates that the path still exists.
- Remove a completed workspace with `qwen4-worker workspace remove NAME --stop`; this removes
  the registry entry and stops only that workspace's container.
- `qwen4-worker watch --multi --all` shows all concurrent runs; audit logs stay shared.

## 5d. Host OpenCode Harness & Fixed Local Loopback Bridge (Skills, MCP, Vision)

Instead of bloating the Podman image with browsers or project toolchains, use the **fixed local loopback bridge** (`http://127.0.0.1:4141`) + **OpenCode host harness**:

```bash
# 1. Start the permanent loopback bridge (auto-started by `qwen4-worker up` / `reconnect`):
#    Hot-reloads rotating Cloudflare Quick Tunnel URLs & API keys from `.env` automatically.
qwen4-worker bridge start
qwen4-worker bridge status

# 2. Wire OpenCode natively (adds `qwen4` provider + `qwen-worker` subagent; non-destructive merge):
qwen4-worker opencode init --global --protocol openai --playwright
#    Or project-local, or `--protocol both` to A/B test OpenAI vs Anthropic routes:
qwen4-worker opencode init --project . --protocol both --playwright
qwen4-worker opencode status

# 3. Direct OpenCode usage (zero dispatch, zero Podman) OR headless audited dispatch from agy/Claude:
opencode run --model qwen4/qwen4-35b-a3b "..."
qwen4-worker dispatch --harness opencode --task-name "feature" --task "..."
```

- **Protocol choice:** `openai` (`/v1/chat/completions`, default) is the first-class llama.cpp path for Qwen 4 tool calling, live `reasoning_effort`, and `mmproj` multimodal vision. Both `/v1/chat/completions` and `/v1/messages` in the Colab proxy support auth, model rewriting, live reasoning, and image-aware context-overflow pruning.
- **Automatic Colab → OpenRouter 1M fallback (two layers):**
  - **Layer 1 (OpenCode native account, zero extra key):** When Colab is offline, `qwen4-worker dispatch --harness opencode` automatically routes to `openrouter/qwen/qwen4-35b-a3b#high` (1M context, high reasoning; disable with `--no-fallback` or `OPENROUTER_FALLBACK=0`). `qwen4-worker up` switches `qwen-worker` to Colab; `qwen4-worker down` / Host Guard idle-stop switches it back to OpenRouter (manual sync: `qwen4-worker opencode sync`).
  - **Layer 2 (Zero-downtime bridge failover):** If `OPENROUTER_API_KEY` is set in `.env`, `http://127.0.0.1:4141/v1` transparently fails over mid-session on Colab 530/502/timeout (`X-Qwen4-Route: openrouter`) and automatically returns to Colab (`X-Qwen4-Route: colab`) as soon as Colab is back up.
- **Vision (`--vision`):** Opt-in via `qwen4-worker up --vision` (or TUI `Profile & GPU` switch). On L4/T4 GPUs, `mmproj_offload` defaults to CPU (`--no-mmproj-offload`) so VRAM stays safe; on A100 GPUs it offloads to GPU.
- **Podman's role:** Keep `--harness podman` (default) for untrusted repositories or strict rootless filesystem isolation; use `--harness opencode` (or `WORKER_HARNESS=opencode`) when the worker needs host skills, `.venv`, local DBs, or Playwright MCP.

## 6. Cost Safety (Colab Compute Units)

Google Colab can reclaim an idle CLI runtime after **~28 minutes** without runtime activity. The CLI records that as `session_terminated` `reason="pruned"`; an explicit stop is `reason="user_requested"`. The in-VM proxy watchdog cannot release the VM.

For long sessions, start the host-side guard (10-minute `colab exec` heartbeat + real idle `colab stop`):

```bash
qwen4-worker guard --daemon          # background; logs in logs/colab_guard.log
qwen4-worker guard --status          # guard PID + last Colab session event/reason
qwen4-worker up --guard              # optionally auto-start it after a successful boot
```

If a new quick-tunnel hostname returns `HTTP 000000`/`530` while the remote stack is healthy, the local resolver may have cached NXDOMAIN. `up`/`reconnect` retry health and do one best-effort `resolvectl flush-caches` automatically (disable with `QWEN4_DISABLE_DNS_FLUSH=1`); they print a clear hint instead of raising a traceback.

Always remind the user (or run when instructed) to stop the remote Colab GPU VM once implementation sessions are finished:

```bash
qwen4-worker down                    # also stops the guard daemon
```
