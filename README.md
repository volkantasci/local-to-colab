# Local-to-Colab Hybrid AI Coding Orchestrator

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![Podman Rootless](https://img.shields.io/badge/container-Podman%20Rootless-892CA0.svg)](https://podman.io/)
[![Colab GPU](https://img.shields.io/badge/inference-Google%20Colab%20GPU-F9AB00.svg)](https://colab.research.google.com/)
[![CI](https://github.com/volkantasci/local-to-colab/actions/workflows/ci.yml/badge.svg)](https://github.com/volkantasci/local-to-colab/actions/workflows/ci.yml)

**Production-grade Supervisor → Worker AI coding orchestration** that lets any local Supervisor agent (**Antigravity CLI**, **Claude Code CLI**, or **OpenCode CLI**) delegate heavy coding, refactoring, boilerplate, and test implementation to a **persistent rootless Podman Claude Code CLI worker** powered by quantized **`Qwen/Qwen4-35B-A3B`** running on **Google Colab** — with deterministic audit gates, live zero-downtime tuning, and strict secret hygiene.

---

## Why This Exists

- **Heavy models without local GPU hardware:** Offload large-context coding work to Free/Pro Google Colab GPUs (T4 16GB, L4 24GB, A100 40GB, A100/H100 80GB) using Unsloth GGUF quantizations, built-in MTP speculative decoding, and unified KV slots.
- **Deterministic supervision instead of blind trust:** Every run produces a script-measured audit bundle (`audit_logs/<run_id>/`) with unified diffs, raw test outputs, untruncated responses, anti-shrinking test checks, forbidden-file checks, and a rubric scorer. **Scripts—not models—produce every number.**
- **Works across any project on your machine:** Install the global `qwen4-worker` CLI once, attach any local repository in ~1 second without restarting Colab, and manage GPU lifecycle, live settings, and parallel git worktrees from a single CLI or interactive Terminal UI.

---

## Architecture

```text
Supervisor Agent (Host: Antigravity CLI / Claude Code CLI / OpenCode CLI)
   │  1. Plans architecture & writes a strict English work order
   │  2. Dispatches via: qwen4-worker dispatch ... (or parallel --worktrees)
   ▼
Persistent Rootless Podman Worker (`qwen4-claude-worker`, `--userns=keep-id`)
   │  Claude Code CLI (`claude --bare -p --output-format stream-json --verbose`)
   │  Node 22 + Python 3 + uv/uvx · executes edits & tests inside `/workspace`
   ▼  HTTPS + constant-time Bearer / x-api-key auth (Cloudflare Tunnel)
Google Colab GPU Inference Stack (`Qwen/Qwen4-35B-A3B`)
   │  Authenticated Edge Proxy (`colab/auth_compat_proxy.py`)
   │    • Native Anthropic `/v1/messages` + zero-buffering SSE streaming
   │    • Context-overflow self-healing auto-prune
   │    • Live zero-downtime hot-reload (`GET/POST /admin/config`)
   │    • Idle telemetry (`/health` `idle_seconds`) consumed by the host-side guard
   │  Upstream: `llama-server` (CUDA 12.8 + MTP) or `vLLM` (FP8 on 80GB)
   ▼
Automated Audit Bundle (`audit_logs/<run_id>/` + `audit_logs/INDEX.md`)
   │  `audit_report.md`, `final_response.md`, `changes.diff`,
   │  `test_output.txt`, `transcript.jsonl`, optional `evaluation.md`
```

---

## GPU Profiles (`config/profiles.yaml`)

| Profile | Target GPU | Quantization / Engine | Unified Context | Parallel Slots | Engram Mode |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `free-t4-16gb` | Colab Free T4 (16 GB) | `UD-IQ2_XXS` (`llama-server`) | 32K | 1 | Lazy SSD mmap |
| `pro-l4-24gb` *(default)* | Colab Pro L4 (24 GB) | `UD-IQ4_XS` (`llama-server`) | 64K–131K | 2 | RAM-pinned (`load-mode=none`) |
| `pro-a100-40gb` | Colab Pro A100 (40 GB) | `UD-Q6_K_XL` (`llama-server`) | 131K | 2 | RAM-pinned (`load-mode=none`) |
| `ultra-a100-80gb` | Colab A100 / H100 (80 GB) | `UD-Q8_K_XL` or `vLLM` FP8 | 131K–262K | 2–4 | Full VRAM resident |

---

## Key Capabilities

- **Keyboard-first Terminal UI (`qwen4-worker tui`):** nmtui/lazygit-inspired section list, `j/k` navigation, modal editors, `s/a/u/d/g/r/f/?/q` actions, dynamic footer hints, VRAM/OOM guard, Host Guard toggle, and live apply. `--classic` keeps the previous mouse-heavy UI.
- **Zero-Downtime Live Hot-Reload:** Update `idle_timeout_minutes` or `reasoning_effort` while Qwen 4 is already running via TUI (`a` apply / `s` save; `--classic` keeps `Ctrl+A`/`Ctrl+S`) or CLI (`qwen4-worker config set idle=45 reasoning=high` / `qwen4-worker config apply`) without restarting the LLM or losing VRAM state. `reasoning_effort=low/high/xhigh` is injected per request via `chat_template_kwargs`, so it changes actual model behavior immediately; `off` relies on thinking-block removal because the Qwen4 template rejects `reasoning_effort=off`.
- **Cost & Session Safety:** Host-side `qwen4-worker guard` sends a 10-minute Colab kernel heartbeat (prevents the platform's ~28-min idle reclaim) and runs a real `colab stop` when `COLAB_IDLE_TIMEOUT_MINUTES` is reached. Also includes automatic `google.colab.runtime.unassign()` in the Colab notebook, `qwen4-worker down`, and lightweight tunnel recovery (`qwen4-worker reconnect`).
- **Deterministic Audit Gate:** Enforces the Strict English Rule, tracks live NDJSON transcripts (`qwen4-worker watch --all`) with a stall guard, supports strict `--read-only` review runs, parses test totals across `pytest`, `node:test`, `cargo test`, `jest`, `vitest`, and `go test`, prevents test-suite shrinking, persists full untruncated `final_response.md`, and scores runs via `docs/RUBRIC.md` (`qwen4-worker score <run_id>`).
- **Parallel Multi-Worker Execution:** Every `dispatch` is isolated by default: it auto-registers the current git worktree and uses its own container. Fan out independent tasks into isolated git worktrees (`qwen4-worker parallel --spec ... --worktrees`), or use explicit per-workdir containers (`qwen4-worker workspace add ...` + `dispatch --workspace ...`), and merge verified branches cleanly (`qwen4-worker merge <branch> --delete`).

---

## Quick Start

### 1. Prerequisites
- Linux host with **rootless Podman** (`podman`), **Git**, **curl**, and **[uv](https://docs.astral.sh/uv/)** (Python 3.11+)
- Google Colab account (Free T4, Pro L4/A100, or Ultra 80GB)
- Optional (recommended for zero-touch automation): [`google-colab-cli`](https://pypi.org/project/google-colab-cli/) (`uv tool install google-colab-cli && colab sessions`)

### 2. Local Setup
```bash
git clone https://github.com/volkantasci/local-to-colab.git
cd local-to-colab

# Install Python dependencies & verify host environment
uv sync --extra dev
make check-env

# Create local .env (never committed) and build the persistent Podman worker
cp .env.example .env
make build
make up

# Install global `qwen4-worker` CLI & Antigravity/Claude/OpenCode skills (one-time)
make install-global
```

### 3. Boot the Colab Qwen 4 Backend

**Option A — Zero-Touch CLI / TUI (Recommended):**
```bash
qwen4-worker tui
# Press Ctrl+U (Save & Launch) — or from CLI directly:
qwen4-worker up --profile pro-l4-24gb --idle-timeout 25 --guard
```

**Option B — Manual Google Colab Notebook:**
1. Upload [`colab/qwen4_colab_server.ipynb`](colab/qwen4_colab_server.ipynb) to Google Colab and select a matching GPU runtime.
2. Configure Cell 1 (`PROFILE`, `IDLE_TIMEOUT_MINUTES`, optional Named Tunnel token) and run **Runtime → Run all**.
3. Copy the printed `COLAB_API_BASE_URL` and `COLAB_API_KEY` into `.env`, then run:
   ```bash
   make restart
   make health
   make smoke-test
   ```

### 4. Use from Any Project Directory
```bash
cd ~/Projects/any-other-project

# Default: isolated auto workspace + dedicated container; no attach needed.
# Dispatch a strict-English coding task:
qwen4-worker dispatch \
  --task-name "implement-feature" \
  --test-cmd "pytest -q" \
  --task "Implement feature X in src/feature.py with unit tests in tests/test_feature.py and confirm pytest -q passes."

# Or run a strict read-only codebase audit:
qwen4-worker dispatch --read-only --task-name "arch-review" --task "Review src/ for edge cases and risks. Do not modify any file."

# Watch Qwen 4 live in another terminal (read-only):
qwen4-worker watch --all          # single newest/active run
qwen4-worker watch --multi --all  # every concurrent parallel/batch agent, color-coded
qwen4-worker watch --list         # list active runs only
```

---

## CLI Reference (`qwen4-worker`)

| Command | Description |
| :--- | :--- |
| `qwen4-worker tui [--classic]` | Keyboard-first Studio: `j/k`, `Enter` edit, `s` save, `a` apply, `u` launch, `d` down, `g` guard, `?` help (`--classic` = old UI) |
| `qwen4-worker up [--here] [FLAGS]` | Provision Colab GPU, boot Qwen 4, sync `.env`, and start Podman worker |
| `qwen4-worker workspace add\|auto\|list\|remove\|resolve` | Register independent workdirs; each gets its own `qwen4-claude-worker-<slug>` container and single mount |
| `qwen4-worker attach [DIR]` | Mount DIR into the **default** container (`/workspace`); restarts only that container |
| `qwen4-worker config [show\|set\|reset\|apply]` | Inspect, update, reset, or hot-reload live settings without restarting Colab |
| `qwen4-worker reconnect [--dry-run]` | Refresh a dropped Cloudflare tunnel without restarting the LLM backend |
| `qwen4-worker guard [--daemon\|--stop\|--status\|--once]` | Host-side keepalive + real idle GPU stop (10-min Colab kernel heartbeat; `COLAB_IDLE_TIMEOUT_MINUTES`) |
| `qwen4-worker down` | Stop the guard daemon and release the remote Colab GPU VM (stops compute billing) |
| `qwen4-worker status` / `health` | Inspect attached workspace, Colab sessions, guard state, last termination reason, Podman worker, and `/health` |
| `qwen4-worker dispatch [ARGS]` | Dispatch a strict-English work order; **isolated auto workspace by default** (`--workspace NAME|auto`, `--shared` for legacy default, `--read-only`, `--revision-of`) |
| `qwen4-worker parallel --spec FILE [--worktrees] [--workspace NAME]` | Run multiple independent work orders concurrently; per-task `workspace:` is supported |
| `qwen4-worker merge [BRANCH] [--delete]` | Safely list or merge `qwen4/*` worktree branches with clean conflict abort |
| `qwen4-worker watch [--all] [--run ID] [--multi\|--runs IDS] [--list] [--color]` | Colorful live transcript: single run, all concurrent parallel agents (`--multi`), or explicit runs (read-only) |
| `qwen4-worker score <run_id>` / `index` | Validate rubric `score.json` → `evaluation.md` and rebuild `audit_logs/INDEX.md` |
| `qwen4-worker prune [--keep 20] [--dry-run]` | Prune old audit run directories while preserving & rebuilding `INDEX.md` |
| `qwen4-worker smoke-test` | Verify 401 auth rejection, SSE streaming, and Claude Code tool calling |

### Independent workdirs / worktrees

**Isolation is the default:** `dispatch` auto-registers the current git worktree (or cwd) and
uses a dedicated container with only that path mounted. No `attach` or registration is needed
for the normal case.

```bash
# Default: isolated auto workspace for the current worktree
qwen4-worker dispatch --task-name "..." --task "..."

# Optional explicit, stable workspace name
qwen4-worker workspace add complete /home/volkan/Projects/dev/VOSLO/complete
qwen4-worker workspace list
qwen4-worker dispatch --workspace complete --task-name "..." --task "..."
qwen4-worker parallel --spec batch.yaml --workspace worktree-a --max-workers 2

# Legacy explicit opt-in: use the single default container
qwen4-worker dispatch --shared --task-name "..." --task "..."
```

Do not use `attach` to switch a container while another agent is working: attach restarts
only the default container. Per-workspace containers are independent and are started on
demand. The shared Colab endpoint still bounds concurrency to its `parallel` slots; use
`watch --multi` to follow all active runs. Remove a finished workspace with
`qwen4-worker workspace remove NAME --stop`.

### Colab session lifetime & keepalive

Google Colab may reclaim an idle CLI runtime after **~28 minutes** without runtime activity (observed consistently; the exact platform policy is undocumented). The CLI history records this as `session_terminated` with `reason="pruned"`; an explicit `colab stop` is recorded as `reason="user_requested"`.

- The in-VM proxy watchdog (`COLAB_IDLE_TIMEOUT_MINUTES`) only terminates the proxy process; it **cannot** release the Colab VM.
- Run `qwen4-worker guard --daemon` (or `qwen4-worker up --guard`) for long sessions. It sends a tiny `colab exec` heartbeat every 10 minutes to keep the VM alive and executes a real host-side `colab stop` when the idle limit is reached.
- `qwen4-worker down` stops the guard and releases the GPU. `qwen4-worker status` shows the guard state and the last `pruned` / `user_requested` reason.
- Config mutations are traced in `logs/config_changes.jsonl` (secret values redacted); session lifecycle events go to `logs/colab_sessions.jsonl`.
- If a freshly created quick-tunnel hostname returns `HTTP 000000`/`530` while the remote stack is healthy, `up`/`reconnect` retry health and perform one best-effort `resolvectl flush-caches` (systemd-resolved) automatically; disable with `QWEN4_DISABLE_DNS_FLUSH=1`. They print a clear hint instead of raising a traceback.

---

## Security & Audit Model

- **Authenticated Edge Proxy:** Every route (`/health`, `/v1/messages`, `/admin/config`, catch-all) enforces constant-time Bearer / `x-api-key` verification (`HTTP 401` on missing/invalid keys).
- **Rootless Isolation:** The worker runs inside rootless Podman with `--userns=keep-id`, locked to `/workspace`, with `claude --bare` to prevent supervisor recursion and telemetry disabled.
- **Secret Hygiene:** `.env`, API keys, tokens, and `audit_logs/` are strictly gitignored and flagged as forbidden files if touched by a worker.
- **CI Verification:** [`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs `py_compile`, `bash -n`, and the full `pytest` suite (`tests/test_orchestrator.py`) on every push and pull request.

---

## Repository Layout

```text
├── colab/
│   ├── auth_compat_proxy.py      # Authenticated Anthropic edge proxy + live /admin/config + idle watchdog
│   ├── remote_bootstrap.py       # Headless Colab VM bootstrapper (used by `qwen4-worker up`)
│   ├── launch_server.py          # Standalone Linux/Colab GPU server launcher
│   └── qwen4_colab_server.ipynb  # Self-contained manual Google Colab notebook
├── config/
│   └── profiles.yaml             # Hardware-calibrated GPU profiles (T4 / L4 / A100 40G / 80G)
├── container/
│   ├── Containerfile             # Rootless Podman worker image (Node 22 + Python 3 + uv + Claude Code CLI)
│   └── entrypoint.sh             # Container startup & Claude Code endpoint configuration
├── docs/
│   ├── CHECK.md                  # Mandatory Supervisor Final Audit Gate checklist
│   ├── RUBRIC.md                 # Objective scoring rubric (TRUSTED / TRUSTED WITH NOTES / NOT TRUSTED)
│   └── WORKER_RULES.md           # Standing worker discipline & two-strike stop rule
├── scripts/
│   ├── qwen4-worker              # Global CLI entry point (usable from any project directory)
│   ├── dispatch.py               # Strict-English work-order dispatcher & deterministic audit generator
│   ├── parallel_dispatch.py      # Concurrent multi-worker batch dispatcher with git worktrees
│   ├── merge_worktree.py         # Safe `qwen4/*` worktree branch merger
│   ├── colab_remote.py           # Colab lifecycle automation (up / down / status / logs / reconnect / config)
│   ├── colab_config.py           # Layered config resolver, VRAM/speed estimator & live hot-reload client
│   ├── qwen_tui.py               # Keyboard-first nmtui/lazygit-style Studio
│   ├── colab_tui.py              # Legacy mouse-heavy Studio (--classic)
│   ├── workspaces.py             # Per-workdir registry (independent containers)
│   ├── workspace_cli.py          # `qwen4-worker workspace` add/list/remove/resolve
│   ├── watch.py                  # Live NDJSON transcript viewer
│   ├── score.py                  # Deterministic rubric validator & evaluation generator
│   ├── index_runs.py             # Cumulative `audit_logs/INDEX.md` builder
│   ├── prune_logs.py             # Audit log retention pruner
│   ├── build_notebook.py         # Generates `colab/qwen4_colab_server.ipynb` with zero drift
│   └── worker.sh                 # Local rootless Podman worker lifecycle script
├── skills/qwen4-worker/          # Cross-agent skill installed by `make install-global`
├── templates/                    # English work-order & parallel batch YAML templates
└── tests/                        # Unit & interactive TUI test suite (36 tests)
```
