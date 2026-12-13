# Local-to-Colab Hybrid AI Coding Orchestrator

Production-grade **Supervisor -> Worker** coding orchestration connecting any host Supervisor CLI (**Antigravity CLI**, **Claude Code CLI**, or **OpenCode CLI**) to a **persistent rootless Podman Claude Code CLI worker** powered by quantized **`Qwen/Qwen4-35B-A3B`** running on **Google Colab**.

## Architecture

1. **Remote Colab Inference Backend (`colab/`, `config/profiles.yaml`)**
   - Subscription-aware GPU profiles:
     - `free-t4-16gb` — Free Colab T4 16GB (`unsloth/Qwen4-35B-A3B-GGUF` `UD-IQ2_XXS`, 32K ctx, lazy SSD-mapped Engram)
     - `pro-l4-24gb` *(default)* — Colab Pro L4 24GB (`UD-IQ4_XS`, 64K ctx, lazy SSD-mapped Engram)
     - `pro-a100-40gb` — Colab Pro A100 40GB (`UD-Q6_K_XL`, 131K ctx)
     - `ultra-a100-80gb` — Colab A100/H100 80GB (`UD-Q8_K_XL` full VRAM resident, or optional `vLLM` with `Qwen/Qwen4-35B-A3B-FP8`)
   - Native Anthropic Messages API (`/v1/messages`, SSE streaming, Jinja/`qwen4` tool calling) fronted by `colab/auth_compat_proxy.py` (constant-time Bearer/`x-api-key` auth on every route + `claude-*` model alias rewriting) and exposed over HTTPS via Cloudflare Tunnel (`cloudflared`).
2. **Persistent Rootless Podman Worker (`container/`, `scripts/worker.sh`)**
   - Stays continuously alive (`sleep infinity`) with `--userns=keep-id` so host file ownership (`UID:GID`) is preserved.
   - Ships Node 22, Python 3, and `uv` / `uvx` for fast Python project & tool management.
   - Pre-configures Claude Code CLI (`~/.claude/settings.json` + `~/.claude.json`) to route exclusively to the Colab Qwen 4 endpoint with telemetry disabled.
3. **Agent-Agnostic Supervisor-Worker Dispatcher (`scripts/dispatch.py`)**
   - Enforces the **Strict English Rule** on every work order sent to the worker.
   - Executes headless worker runs via `podman exec ... claude --bare -p --output-format stream-json --verbose`, streaming NDJSON with a **stall guard** that warns on idle transcripts.
   - Runs deterministic, script-measured hygiene checks: test anti-shrinking (test count may never drop), forbidden-file detection (`.env`, keys, `audit_logs/`, caches), and multi-runner test summary parsing for pytest, node:test, cargo test, jest/vitest, and go test.
   - Strict `--read-only` review mode: the run fails hygiene if the repo changes at all.
   - Automatically generates an audit bundle under `audit_logs/<run_id>/` — including an untruncated `final_response.md`, `changes.diff`, `test_output.txt`, and latency & token metrics — for the mandatory **Supervisor Final Audit Gate**.
   - Live transcript watching (`qwen4-worker watch --all`), deterministic rubric scoring (`qwen4-worker score <run_id>`), and a cumulative run dashboard (`audit_logs/INDEX.md`) rebuilt after every run.
   - Universal agent discovery files: `AGENTS.md`, `CLAUDE.md`, `GEMINI.md`, `.agents/rules/supervisor-worker.md`, and `opencode.json`.

## Quick Start

```bash
# 1. Verify local tools, .venv, rootless Podman & auth
uv sync --extra dev
make check-env

# 2. Copy .env template and build/start the persistent worker
cp .env.example .env
make build
make up
make status

# 3A. RECOMMENDED (Zero-touch CLI automation via google-colab-cli):
#     uv tool install google-colab-cli
#     colab sessions          # one-time Google OAuth consent
#     make colab-up           # provisions GPU, boots Qwen 4, updates .env & restarts worker!
#     # When done: make colab-down (stops VM & saves Colab compute units)

# 3B. ALTERNATIVE (Manual Colab browser notebook):
#     Upload colab/qwen4_colab_server.ipynb to Google Colab, select GPU (e.g. L4), Run All,
#     copy COLAB_API_BASE_URL & COLAB_API_KEY into .env, then run:
make restart
make health

# 4. Run Phase 4 automated smoke tests (auth rejection, SSE streaming, Claude Code tool calling)
make smoke-test

# 5. Install global `qwen4-worker` CLI & Antigravity/Claude/OpenCode skills (one-time)
make install-global

# 6. Use from ANY project directory on your machine:
cd ~/Projects/any-other-project
qwen4-worker tui              # interactive Terminal UI (VRAM estimator, quant, ctx, MTP, reasoning)
qwen4-worker config show      # view active config table (CLI > .env > profiles.yaml)
qwen4-worker up --here --ctx-size 98304 --reasoning high   # CLI overrides .env on the fly
# (or: qwen4-worker attach . if Colab is already running)
agy                           # or: claude / opencode — say "implement with qwen4-worker"

# 7. Dispatch single or parallel strict-English work orders
qwen4-worker dispatch \
  --task-name "demo-task" \
  --workdir "sandbox" \
  --test-cmd "pytest -q" \
  --task "Create hello.py and test_hello.py with unit tests and confirm pytest -q passes."

qwen4-worker parallel --spec templates/parallel_batch.yaml --max-workers 2 --worktrees

# 8. Watch, score, and audit runs
qwen4-worker watch --all               # live transcript viewer (read-only; Ctrl+C stops watch only)
qwen4-worker dispatch \
  --read-only \
  --task-name "audit-task" \
  --task "Review the sandbox module and report risks. Do not modify any file."
qwen4-worker score <run_id>            # rubric scoring -> evaluation.md (validated against measured checks)
qwen4-worker index                     # rebuild audit_logs/INDEX.md run dashboard
qwen4-worker prune --keep 20 [--dry-run]   # delete all but the 20 newest audit runs (never touches INDEX.md)

# 9. Lifecycle & maintenance
qwen4-worker merge [BRANCH] [--no-ff|--squash] [--delete] [--dry-run]  # safely merge qwen4/* worker branches
qwen4-worker reconnect [--dry-run]     # refresh a dropped Cloudflare tunnel without restarting the LLM
qwen4-worker config set idle=45 reasoning=high   # saves .env AND hot-reloads live on running Colab (zero downtime)
qwen4-worker config apply              # push live settings (idle timeout, reasoning) to running Colab without restart
qwen4-worker down                      # stop Colab GPU (also: COLAB_IDLE_TIMEOUT_MINUTES in .env or TUI [Ctrl+A] auto-stops
                                       # an idle GPU after N minutes with no authorized traffic)

# 10. GitHub Actions CI (.github/workflows/ci.yml) runs syntax checks and the pytest suite on push/PR.
```
