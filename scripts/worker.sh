#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
ENV_FILE="${ENV_FILE:-${ROOT_DIR}/.env}"

load_env() {
  # Explicit caller overrides (per-workspace containers) must survive `.env` sourcing.
  local _workspace_override="${WORKSPACE_DIR:-}"
  local _container_override="${WORKER_CONTAINER_NAME:-}"
  local _image_override="${WORKER_IMAGE_NAME:-}"
  if [ -f "${ENV_FILE}" ]; then
    set -a
    # shellcheck disable=SC1090
    source "${ENV_FILE}"
    set +a
  fi
  if [ -n "${_workspace_override}" ]; then export WORKSPACE_DIR="${_workspace_override}"; fi
  if [ -n "${_container_override}" ]; then export WORKER_CONTAINER_NAME="${_container_override}"; fi
  if [ -n "${_image_override}" ]; then export WORKER_IMAGE_NAME="${_image_override}"; fi
  export COLAB_PROFILE="${COLAB_PROFILE:-pro-l4-24gb}"
  export COLAB_API_BASE_URL="${COLAB_API_BASE_URL:-http://127.0.0.1:8080}"
  export COLAB_API_KEY="${COLAB_API_KEY:-placeholder}"
  export COLAB_SERVED_MODEL="${COLAB_SERVED_MODEL:-qwen4-35b-a3b}"
  export WORKSPACE_DIR="${WORKSPACE_DIR:-${ROOT_DIR}}"
  export WORKER_CONTAINER_NAME="${WORKER_CONTAINER_NAME:-qwen4-claude-worker}"
  export WORKER_IMAGE_NAME="${WORKER_IMAGE_NAME:-localhost/local-to-colab-worker:latest}"
  export WORKER_SANDBOX_MODE="${WORKER_SANDBOX_MODE:-container}"
}

volume_mount_flag() {
  if command -v selinuxenabled >/dev/null 2>&1 && selinuxenabled; then
    echo "${WORKSPACE_DIR}:/workspace:Z"
  else
    echo "${WORKSPACE_DIR}:/workspace"
  fi
}

is_running() {
  podman ps --format '{{.Names}}' | grep -Fxq "${WORKER_CONTAINER_NAME}"
}

container_exists() {
  podman ps -a --format '{{.Names}}' | grep -Fxq "${WORKER_CONTAINER_NAME}"
}

cmd_build() {
  echo "[worker] Building rootless Podman image ${WORKER_IMAGE_NAME} ..."
  podman build \
    -t "${WORKER_IMAGE_NAME}" \
    -f "${ROOT_DIR}/container/Containerfile" \
    "${ROOT_DIR}/container"
}

cmd_up() {
  if ! podman image exists "${WORKER_IMAGE_NAME}"; then
    echo "[worker] Image ${WORKER_IMAGE_NAME} not found; building first..."
    cmd_build
  fi

  if is_running; then
    echo "[worker] Container '${WORKER_CONTAINER_NAME}' is already running."
    echo "[worker] Run './scripts/worker.sh restart' if you updated .env."
    return 0
  fi

  if container_exists; then
    echo "[worker] Removing stopped container '${WORKER_CONTAINER_NAME}' before fresh start..."
    podman rm -f "${WORKER_CONTAINER_NAME}" >/dev/null
  fi

  local mount_spec
  mount_spec="$(volume_mount_flag)"
  echo "[worker] Starting persistent rootless container '${WORKER_CONTAINER_NAME}'..."
  echo "[worker] Mounting host workspace '${WORKSPACE_DIR}' -> '/workspace' (--userns=keep-id, uid=$(id -u), gid=$(id -g))"

  podman run -d \
    --name "${WORKER_CONTAINER_NAME}" \
    --userns=keep-id \
    --user "$(id -u):$(id -g)" \
    --init \
    --restart unless-stopped \
    --workdir /workspace \
    -v "${mount_spec}" \
    -e "COLAB_PROFILE=${COLAB_PROFILE}" \
    -e "COLAB_API_BASE_URL=${COLAB_API_BASE_URL}" \
    -e "COLAB_API_KEY=${COLAB_API_KEY}" \
    -e "COLAB_SERVED_MODEL=${COLAB_SERVED_MODEL}" \
    -e "ANTHROPIC_BASE_URL=${COLAB_API_BASE_URL}" \
    -e "ANTHROPIC_AUTH_TOKEN=${COLAB_API_KEY}" \
    -e "ANTHROPIC_API_KEY=${COLAB_API_KEY}" \
    -e "ANTHROPIC_MODEL=${COLAB_SERVED_MODEL}" \
    -e "ANTHROPIC_DEFAULT_OPUS_MODEL=${COLAB_SERVED_MODEL}" \
    -e "ANTHROPIC_DEFAULT_SONNET_MODEL=${COLAB_SERVED_MODEL}" \
    -e "ANTHROPIC_DEFAULT_HAIKU_MODEL=${COLAB_SERVED_MODEL}" \
    -e "CLAUDE_CODE_SUBAGENT_MODEL=${COLAB_SERVED_MODEL}" \
    -e "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1" \
    -e "CLAUDE_CODE_ATTRIBUTION_HEADER=0" \
    -e "DISABLE_TELEMETRY=1" \
    -e "DISABLE_ERROR_REPORTING=1" \
    -e "WORKER_SANDBOX_MODE=${WORKER_SANDBOX_MODE}" \
    "${WORKER_IMAGE_NAME}" >/dev/null

  sleep 1
  if is_running; then
    echo "[worker] Container '${WORKER_CONTAINER_NAME}' is UP."
    podman logs --tail 10 "${WORKER_CONTAINER_NAME}"
  else
    echo "[worker] ERROR: Container failed to stay running!" >&2
    podman logs "${WORKER_CONTAINER_NAME}" >&2 || true
    exit 1
  fi
}

cmd_down() {
  if container_exists; then
    echo "[worker] Stopping and removing '${WORKER_CONTAINER_NAME}'..."
    podman rm -f "${WORKER_CONTAINER_NAME}" >/dev/null
    echo "[worker] Container removed."
  else
    echo "[worker] Container '${WORKER_CONTAINER_NAME}' does not exist."
  fi
}

cmd_restart() {
  cmd_down
  cmd_up
}

cmd_status() {
  if is_running; then
    podman ps --filter "name=^${WORKER_CONTAINER_NAME}$" --format "table {{.Names}}\t{{.Status}}\t{{.Image}}"
    echo "--- Container identity & Claude Code ---"
    podman exec "${WORKER_CONTAINER_NAME}" bash -lc 'echo "uid=$(id -u) gid=$(id -g) claude=$(claude --version 2>&1 | head -n 1) url=${ANTHROPIC_BASE_URL} model=${ANTHROPIC_MODEL}"'
  elif container_exists; then
    echo "[worker] Container '${WORKER_CONTAINER_NAME}' exists but is STOPPED."
    podman ps -a --filter "name=^${WORKER_CONTAINER_NAME}$" --format "table {{.Names}}\t{{.Status}}\t{{.Image}}"
    exit 1
  else
    echo "[worker] Container '${WORKER_CONTAINER_NAME}' is NOT created."
    exit 1
  fi
}

cmd_health() {
  local rc=0
  echo "=== 1. Podman Worker Container ==="
  if is_running; then
    local claude_ver
    claude_ver="$(podman exec "${WORKER_CONTAINER_NAME}" claude --version 2>&1 | head -n 1 || echo 'MISSING')"
    local uid_check
    uid_check="$(podman exec "${WORKER_CONTAINER_NAME}" id -u)"
    echo "PASS: Container '${WORKER_CONTAINER_NAME}' running (uid=${uid_check}, claude=${claude_ver})"

    # Pre-flight: verify Python tooling, sandbox policy, and fast Claude CLI startup inside /workspace
    if ! podman exec -i -e "HEALTH_SANDBOX_MODE=${WORKER_SANDBOX_MODE}" "${WORKER_CONTAINER_NAME}" python3 - <<'PY'; then
import importlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

failed = False
sandbox_mode = os.environ.get("HEALTH_SANDBOX_MODE", "container").strip().lower()

# 1. Required Python & CLI tooling (supports repo .claude/hooks/*.py and basic checks)
py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
missing_tools = []
tool_versions = [f"python3={py_ver}"]
for bin_name, ver_args in (("pytest", ["--version"]), ("ruff", ["--version"])):
    if shutil.which(bin_name) is None:
        missing_tools.append(bin_name)
    else:
        cp = subprocess.run([bin_name, *ver_args], text=True, capture_output=True)
        first = (cp.stdout or cp.stderr).strip().splitlines()
        tool_versions.append(f"{bin_name}={first[0]}" if first else f"{bin_name}=ok")
try:
    yaml_mod = importlib.import_module("yaml")
    tool_versions.append(f"pyyaml={getattr(yaml_mod, '__version__', 'ok')}")
except ImportError:
    missing_tools.append("pyyaml")

if missing_tools:
    print(f"FAIL: Worker tooling missing inside container: {', '.join(missing_tools)} (rebuild via ./scripts/worker.sh build)")
    failed = True
else:
    print(f"PASS: Worker tooling ready ({', '.join(tool_versions)})")

# 2. Sandbox binaries & nested bwrap /proc probe
has_bwrap = shutil.which("bwrap") is not None
has_socat = shutil.which("socat") is not None
nested_bwrap_ok = False
nested_bwrap_err = ""
if has_bwrap:
    bp = subprocess.run(
        ["bwrap", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "--unshare-pid", "--", "true"],
        text=True,
        capture_output=True,
    )
    nested_bwrap_ok = bp.returncode == 0
    nested_bwrap_err = (bp.stderr or bp.stdout).strip().splitlines()[0] if not nested_bwrap_ok and (bp.stderr or bp.stdout).strip() else ""

if sandbox_mode == "bwrap":
    if not has_bwrap or not has_socat:
        print(f"FAIL: WORKER_SANDBOX_MODE=bwrap requires bubblewrap & socat (bwrap={has_bwrap}, socat={has_socat})")
        failed = True
    elif not nested_bwrap_ok:
        print(
            f"FAIL: WORKER_SANDBOX_MODE=bwrap cannot mount nested /proc inside rootless Podman "
            f"({nested_bwrap_err or 'Operation not permitted'}). Use WORKER_SANDBOX_MODE=container."
        )
        failed = True
    else:
        print("PASS: Sandbox policy=bwrap (bwrap + socat installed and nested /proc probe succeeded)")
else:
    settings_path = Path(os.environ.get("HOME", "/home/worker")) / ".claude" / "settings.json"
    user_sbx_disabled = False
    if settings_path.exists():
        try:
            sdata = json.loads(settings_path.read_text(encoding="utf-8"))
            sbx = sdata.get("sandbox") or {}
            user_sbx_disabled = (sbx.get("enabled") is False) and (sbx.get("failIfUnavailable") is False)
        except Exception:
            user_sbx_disabled = False
    bwrap_note = "nested bwrap=/proc blocked as expected under rootless Podman" if not nested_bwrap_ok else "nested bwrap=/proc available"
    if not user_sbx_disabled:
        print(
            "WARN: Container ~/.claude/settings.json lacks sandbox override (restart worker via ./scripts/worker.sh restart)"
        )
    print(
        f"PASS: Sandbox policy=container (rootless Podman isolation; bwrap={has_bwrap}, socat={has_socat}; {bwrap_note})"
    )

# 3. Fast Claude Code CLI startup & sandbox settings pre-flight in /workspace (no Colab API call)
t0 = time.monotonic()
probe_settings = {"env": {"ANTHROPIC_BASE_URL": "http://127.0.0.1:1"}}
if sandbox_mode != "bwrap":
    probe_settings["sandbox"] = {"enabled": False, "failIfUnavailable": False}
cmd = [
    "claude", "--bare", "-p",
    "--output-format", "stream-json", "--verbose",
    "--no-session-persistence",
    "--permission-mode", "bypassPermissions",
    "--settings", json.dumps(probe_settings, separators=(",", ":")),
    "health-probe",
]
proc = subprocess.Popen(cmd, cwd="/workspace", stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
init_ev = None
err_ev = None
try:
    assert proc.stdout is not None
    while time.monotonic() - t0 < 5.0:
        line = proc.stdout.readline()
        if not line:
            break
        s = line.strip()
        if not s.startswith("{"):
            continue
        try:
            ev = json.loads(s)
        except json.JSONDecodeError:
            continue
        if ev.get("type") == "system" and ev.get("subtype") == "init":
            init_ev = ev
            break
        if ev.get("type") == "result" and ev.get("is_error"):
            err_ev = ev
            break
finally:
    proc.terminate()
    try:
        proc.wait(timeout=2)
    except subprocess.TimeoutExpired:
        proc.kill()

elapsed_ms = round((time.monotonic() - t0) * 1000)
if init_ev:
    print(
        f"PASS: Claude CLI pre-flight init OK in {elapsed_ms}ms "
        f"(cwd={init_ev.get('cwd')}, sandbox_enabled={init_ev.get('sandbox_enabled')})"
    )
elif err_ev:
    reason = err_ev.get("startup_failure_reason") or "startup_error"
    errs = "; ".join(str(e) for e in (err_ev.get("errors") or []))[:260]
    print(f"FAIL: Claude CLI pre-flight failed in {elapsed_ms}ms ({reason}): {errs}")
    failed = True
else:
    stderr_txt = (proc.stderr.read() if proc.stderr else "").strip().replace("\n", " ")[:260]
    print(f"FAIL: Claude CLI pre-flight did not emit init within {elapsed_ms}ms: {stderr_txt or 'no output'}")
    failed = True

sys.exit(1 if failed else 0)
PY
      rc=1
    fi
  else
    echo "FAIL: Container '${WORKER_CONTAINER_NAME}' is not running. Start with: ./scripts/worker.sh up"
    rc=1
  fi

  echo "=== 2. Remote Colab Qwen 4 Endpoint ==="
  if [[ "${COLAB_API_BASE_URL}" == *"replace-with-your-tunnel"* ]] || [[ "${COLAB_API_KEY}" == *"replace-with"* ]]; then
    echo "WARN: .env still contains placeholder COLAB_API_BASE_URL or COLAB_API_KEY (complete Phase 3 Colab setup)."
    rc=1
  else
    local body_file http_code
    body_file="$(mktemp)"
    http_code="$(curl -sS -o "${body_file}" -w '%{http_code}' --max-time 15 \
      -H "Authorization: Bearer ${COLAB_API_KEY}" \
      "${COLAB_API_BASE_URL%/}/health" 2>/dev/null || echo '000')"
    if [ "${http_code}" = "200" ]; then
      echo "PASS: Host -> Colab /health HTTP 200: $(cat "${body_file}")"
    elif [ "${http_code}" = "530" ]; then
      echo "FAIL: Host -> Colab /health HTTP 530 (Cloudflare Tunnel unreachable — Colab VM stopped or tunnel dropped; run 'qwen4-worker up' or 'qwen4-worker reconnect')"
      rc=1
    else
      local err_preview
      err_preview="$(tr '\r\n' ' ' < "${body_file}" 2>/dev/null | head -c 200 || true)"
      if [[ "${err_preview,,}" == *"<!doctype html"* ]] || [[ "${err_preview,,}" == *"<html"* ]]; then
        echo "FAIL: Host -> Colab /health HTTP ${http_code} (HTML error response from tunnel/gateway)"
      else
        echo "FAIL: Host -> Colab /health HTTP ${http_code}: ${err_preview}"
      fi
      rc=1
    fi
    rm -f "${body_file}"

    if is_running; then
      local in_code
      in_code="$(podman exec "${WORKER_CONTAINER_NAME}" curl -sS -o /dev/null -w '%{http_code}' --max-time 15 \
        -H "Authorization: Bearer ${COLAB_API_KEY}" \
        "${COLAB_API_BASE_URL%/}/health" 2>/dev/null || echo '000')"
      if [ "${in_code}" = "200" ]; then
        echo "PASS: Container -> Colab /health HTTP 200"
      else
        echo "FAIL: Container -> Colab /health HTTP ${in_code}"
        rc=1
      fi
    fi
  fi
  return "${rc}"
}

cmd_shell() {
  if ! is_running; then
    echo "[worker] Container '${WORKER_CONTAINER_NAME}' is not running. Starting it first..."
    cmd_up
  fi
  exec podman exec -it "${WORKER_CONTAINER_NAME}" bash
}

cmd_logs() {
  podman logs --tail "${1:-100}" "${WORKER_CONTAINER_NAME}"
}

cmd_exec() {
  if ! is_running; then
    echo "[worker] ERROR: Container '${WORKER_CONTAINER_NAME}' is not running." >&2
    exit 1
  fi
  exec podman exec "${WORKER_CONTAINER_NAME}" "$@"
}

cmd_dispatch() {
  local py="python3"
  if [ -x "${ROOT_DIR}/.venv/bin/python" ]; then
    py="${ROOT_DIR}/.venv/bin/python"
  fi
  exec "${py}" "${ROOT_DIR}/scripts/dispatch.py" "$@"
}

usage() {
  cat <<'EOF'
Usage: ./scripts/worker.sh <command> [args...]

Commands:
  build             Build the rootless Podman Claude Code worker image
  up                Start the persistent background worker container
  down              Stop and remove the worker container
  restart           Recreate the worker container (applies updated .env)
  status            Show container state, UID mapping, and Claude Code version
  health            Check both Podman worker readiness and Colab Qwen 4 /health
  shell             Attach an interactive bash shell inside the worker container
  logs [N]          Show last N container log lines (default: 100)
  exec <cmd...>     Execute an arbitrary command inside the worker container
  dispatch [args..] Dispatch an English work order via scripts/dispatch.py
EOF
}

load_env
subcmd="${1:-help}"
shift || true

case "${subcmd}" in
  build)    cmd_build "$@" ;;
  up)       cmd_up "$@" ;;
  down)     cmd_down "$@" ;;
  restart)  cmd_restart "$@" ;;
  status)   cmd_status "$@" ;;
  health)   cmd_health "$@" ;;
  shell)    cmd_shell "$@" ;;
  logs)     cmd_logs "$@" ;;
  exec)     cmd_exec "$@" ;;
  dispatch) cmd_dispatch "$@" ;;
  help|-h|--help) usage ;;
  *)
    echo "Unknown command: ${subcmd}" >&2
    usage >&2
    exit 2
    ;;
esac
