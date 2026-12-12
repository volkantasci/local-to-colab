#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

echo "=== Local Prerequisites ==="
for cmd in podman python3 git curl jq make; do
  if command -v "${cmd}" >/dev/null 2>&1; then
    printf "  [OK] %-10s %s\n" "${cmd}" "$("${cmd}" --version 2>&1 | head -n 1)"
  else
    printf "  [MISSING] %-10s\n" "${cmd}"
  fi
done

echo "=== Rootless Podman Check ==="
podman info --format '  rootless={{.Host.Security.Rootless}} graph={{.Store.GraphDriverName}} net={{.Host.NetworkBackend}}'

echo "=== Supervisor & Colab CLIs ==="
export PATH="${HOME}/.local/bin:${PATH}"
for cli in agy claude opencode colab; do
  if command -v "${cli}" >/dev/null 2>&1; then
    if [ "${cli}" = "colab" ]; then
      ver="$("${cli}" version 2>&1 | head -n 1 || echo 'installed')"
    else
      ver="$("${cli}" --version 2>&1 | head -n 1 || echo 'installed')"
    fi
    printf "  [OK] %-10s %s\n" "${cli}" "${ver}"
  else
    printf "  [OPT] %-10s not installed\n" "${cli}"
  fi
done

echo "=== Local Python .venv ==="
if [ -x "${ROOT_DIR}/.venv/bin/python" ]; then
  echo "  [OK] .venv ready ($("${ROOT_DIR}/.venv/bin/python" --version))"
else
  echo "  [OPT] .venv not created (run: uv sync --extra dev)"
fi

echo "=== Antigravity CLI Auth Status ==="
if command -v agy >/dev/null 2>&1; then
  if agy usage >/dev/null 2>&1; then
    echo "  [OK] agy is authenticated (Ultra/Google account active)."
  else
    echo "  [ACTION NEEDED] Run 'agy login' to authenticate Antigravity CLI."
  fi
fi

echo "=== Local .env Configuration ==="
if [ -f "${ROOT_DIR}/.env" ]; then
  echo "  [OK] ${ROOT_DIR}/.env exists."
  if grep -q "replace-with" "${ROOT_DIR}/.env"; then
    echo "  [PENDING] .env still contains placeholder tunnel URL/key — complete Colab deployment."
  else
    echo "  [OK] .env appears populated with tunnel URL and API key."
  fi
else
  echo "  [MISSING] Copy .env.example to .env and populate COLAB_API_BASE_URL + COLAB_API_KEY."
fi
