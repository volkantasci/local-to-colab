---
name: qwen4-worker
description: >-
  Delegate heavy coding, refactoring, boilerplate, and unit test implementation from any
  project directory to the persistent rootless Podman Claude Code CLI worker(s) backed by
  quantized Qwen 4 on Google Colab using the `qwen4-worker` CLI. Use whenever the user asks
  to use the Qwen 4 worker, offload implementation to Colab/Podman sub-agent(s), run parallel
  Qwen 4 coding workers, or manage the Colab Qwen 4 GPU server (`up`, `down`, `guard`, `attach`, `health`).
---

# Skill: Qwen 4 Supervisor-Worker Orchestrator (`qwen4-worker`)

You are the **Supervisor Agent** running on the host (Antigravity CLI, Claude Code CLI, or OpenCode CLI). Your role is to plan architecture, write strict **English** work orders, delegate implementation to the Podman Claude Code CLI worker(s) powered by Colab `Qwen/Qwen4-35B-A3B`, and rigorously audit every generated diff and test run before accepting.

## 1. Pre-Flight & Project Attachment (Works from ANY Directory)

Before dispatching tasks in the current project:

```bash
# 1. Check currently attached workspace and endpoint health
qwen4-worker health

# 2. If the current project is not yet mounted at /workspace, attach it (~1s, keeps Colab alive):
qwen4-worker attach .

# 3. If Colab Qwen 4 is not running yet (ask/inform the user first since GPU uses compute units):
qwen4-worker up --here
#    CLI overrides `.env` on the fly (e.g. --profile, --gpu, --quant, --ctx-size, --reasoning, --no-mtp, --save):
#    qwen4-worker up --here --profile pro-l4-24gb --ctx-size 98304 --reasoning high
#    Transient HTTP 503 GPU capacity errors automatically retry with bounded backoff (--provision-retries 5 --provision-wait 20).
#    Interactive Terminal UI / config inspection:
#    qwen4-worker tui             # interactive Textual TUI
#    qwen4-worker config show     # inspect effective config + VRAM estimate
```

## 2. Strict English Rule (Mandatory & Enforced)

Every prompt, work order, acceptance criterion, and revision order sent to `qwen4-worker dispatch` or `qwen4-worker parallel` **MUST be written in clear, precise, unambiguous English** — even if the user converses with you in another language.

Always include:
1. **Objective** (exact deliverable — avoid anchoring the Worker with assumed answers; ask open verification questions)
2. **Target Scope & Files** (exact relative paths + out-of-scope boundaries; pass `--read-only` for pure reviews; exclude generated/bulky files such as `.ipynb`, `uv.lock`, `package-lock.json`, `node_modules/`, and binaries)
3. **Atomic Checklist (`C1.`, `C2.`, `C3.`) & Specification** (signatures, types, error handling, edge cases)
4. **Verification & Acceptance Criteria** (exact test command; Worker follows `docs/WORKER_RULES.md`, two-strike stop rule, and ends with `REPORT COMPLETE`)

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

# Watch Qwen 4 live in another terminal (read-only; Ctrl+C stops watch only):
qwen4-worker watch --all          # single newest/active run
qwen4-worker watch --multi --all  # every concurrent parallel/batch agent, color-coded
qwen4-worker watch --list         # list active runs only
```

- Use `--task-file path/to/work_order.en.md` for long structured work orders.
- Pass `--auto-attach` to automatically attach the current git repo root if not yet mounted.
- **Host vs. Container verification:** `--test-cmd` runs inside the container (which ships `python3`, `pytest`, `ruff`, `pyyaml`, `uv`, `bubblewrap`, `socat`). When a target repo's `.venv/bin/python` symlinks to a host-only interpreter, pass `--host-test-cmd "<cmd>"` (or `--test-cmd "<cmd>" --test-on-host`) so verification executes on the host in `<WORKSPACE_DIR>/<workdir>`.
- **Sandbox policy (`--sandbox-mode` / `WORKER_SANDBOX_MODE`):** Defaults to `container` — rootless Podman (`--userns=keep-id`) is the isolation boundary and explicitly overrides project `.claude/settings.local.json` `sandbox.enabled` / `failIfUnavailable` because the Linux kernel blocks nested `bwrap --proc /proc` inside rootless containers. Pass `--sandbox-mode bwrap` only on runtimes that permit nested `/proc` mounts.
- `qwen4-worker health` pre-flights container tooling (`python3`, `pytest`, `ruff`, `pyyaml`), sandbox policy, fast Claude CLI startup in `/workspace`, and remote Colab `/health`.
- Audit bundles (`audit_report.md`, `changes.diff`, `transcript.jsonl`, `test_output.txt`) and the cumulative run table (`audit_logs/INDEX.md`) are saved under `/home/volkan/Projects/dev/local-to-colab/audit_logs/`.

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

## 5b. Fable5 Coding Distilled Profiles

`banyohavlusu23/Qwen4-35B-A3B-Fable-5-Coding-Distilled-GGUF` is a coding/debugging fine-tune
of Qwen4-35B-A3B. Its GGUFs omit the unchanged engram/PLE table; the profiles reuse Unsloth's
existing `-00002-of-00002.gguf` engram shard via `--ple` (no duplicate PLE download if the base profile cache exists).

```bash
qwen4-worker up --profile fable5-l4-24gb --save --guard
qwen4-worker up --profile fable5-a100-40gb --save --guard
qwen4-worker up --profile fable5-a100-80gb --save --guard

# Same-VM quant switch (no VM restart; llama-server reloads):
qwen4-worker up --profile fable5-a100-40gb --quant F5-Q4_K_M --save
```

TUI: select **Model Family → Fable5 Coding Distilled**; GPU presets map to the matching
`fable5-*` profile. Allowed F5 quants: `F5-IQ2_XXS`, `F5-IQ2_XS`, `F5-IQ4_XS`, `F5-Q3_K_M`,
`F5-Q4_K_M`, `F5-Q6_K`, `F5-Q8_0`. vLLM FP8 is base-model-only.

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
