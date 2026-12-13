#!/usr/bin/env bash
set -euo pipefail

# Ensure HOME is writable even when invoked with arbitrary rootless UID/GID mapping
if [ ! -w "${HOME:-/home/worker}" ]; then
  export HOME="/tmp/worker-home"
fi
mkdir -p "${HOME}/.claude"

export WORKER_RENDER_MODEL="${COLAB_SERVED_MODEL:-${ANTHROPIC_MODEL:-qwen4-35b-a3b}}"
export WORKER_RENDER_BASE_URL="${ANTHROPIC_BASE_URL:-${COLAB_API_BASE_URL:-http://127.0.0.1:8080}}"
export WORKER_RENDER_TOKEN="${ANTHROPIC_AUTH_TOKEN:-${ANTHROPIC_API_KEY:-${COLAB_API_KEY:-placeholder}}}"
export WORKER_SANDBOX_MODE="${WORKER_SANDBOX_MODE:-container}"

# Render clean ~/.claude/settings.json routing all requests & model tiers to Colab Qwen 4.
# Under WORKER_SANDBOX_MODE=container (default), rootless Podman (--userns=keep-id) is the
# isolation boundary and Claude's nested bwrap sandbox is explicitly disabled because the Linux
# kernel forbids unprivileged nested `/proc` mounts inside a rootless container user namespace.
python3 - <<'PY'
import json
import os
from pathlib import Path

home = Path(os.environ["HOME"])
claude_dir = home / ".claude"
claude_dir.mkdir(parents=True, exist_ok=True)

model = os.environ["WORKER_RENDER_MODEL"]
base_url = os.environ["WORKER_RENDER_BASE_URL"]
token = os.environ["WORKER_RENDER_TOKEN"]
sandbox_mode = os.environ.get("WORKER_SANDBOX_MODE", "container").strip().lower()

settings = {
    "env": {
        "ANTHROPIC_BASE_URL": base_url,
        "ANTHROPIC_AUTH_TOKEN": token,
        "ANTHROPIC_API_KEY": token,
        "ANTHROPIC_MODEL": model,
        "ANTHROPIC_DEFAULT_OPUS_MODEL": model,
        "ANTHROPIC_DEFAULT_SONNET_MODEL": model,
        "ANTHROPIC_DEFAULT_HAIKU_MODEL": model,
        "CLAUDE_CODE_SUBAGENT_MODEL": model,
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        "CLAUDE_CODE_ATTRIBUTION_HEADER": "0",
        "DISABLE_TELEMETRY": "1",
        "DISABLE_ERROR_REPORTING": "1",
    },
    "includeCoAuthoredBy": False,
}
if sandbox_mode != "bwrap":
    settings["sandbox"] = {
        "enabled": False,
        "failIfUnavailable": False,
    }
(claude_dir / "settings.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")

# Pre-seed onboarding & workspace trust flags so interactive/headless sessions never block on prompts
state_file = home / ".claude.json"
state = {}
if state_file.exists():
    try:
        state = json.loads(state_file.read_text(encoding="utf-8"))
    except Exception:
        state = {}
state.update({
    "hasCompletedOnboarding": True,
    "bypassPermissionsModeAccepted": True,
    "theme": "dark",
})
projects = state.setdefault("projects", {})
ws = projects.setdefault("/workspace", {})
ws["hasTrustDialogAccepted"] = True
ws["hasCompletedProjectOnboarding"] = True
state_file.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
PY

echo "[worker] Persistent Podman Claude Code worker started."
echo "[worker] uid=$(id -u) gid=$(id -g) home=${HOME} workdir=$(pwd)"
echo "[worker] claude=$(claude --version 2>&1 | head -n 1 || echo 'unknown')"
echo "[worker] target_base_url=${WORKER_RENDER_BASE_URL} model=${WORKER_RENDER_MODEL} sandbox_mode=${WORKER_SANDBOX_MODE}"

# If explicit command args were provided, execute them; otherwise stay alive cleanly
if [ "$#" -gt 0 ]; then
  exec "$@"
fi

trap 'echo "[worker] Shutting down cleanly..."; exit 0' TERM INT
while true; do
  sleep 3600 &
  wait $!
done
