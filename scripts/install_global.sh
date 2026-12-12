#!/usr/bin/env bash
set -euo pipefail

# Install global `qwen4-worker` CLI symlink and global skills for
# Antigravity CLI (`agy`), Claude Code CLI (`claude`), and OpenCode CLI (`opencode`).

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ORCH_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

BIN_TARGET="${HOME}/.local/bin/qwen4-worker"
SKILL_SRC="${ORCH_DIR}/skills/qwen4-worker"

mkdir -p "${HOME}/.local/bin"
ln -sfn "${ORCH_DIR}/scripts/qwen4-worker" "${BIN_TARGET}"
echo "[install-global] Linked CLI   : ${BIN_TARGET} -> ${ORCH_DIR}/scripts/qwen4-worker"

install_skill_link() {
  local parent_dir="$1"
  local label="$2"
  mkdir -p "${parent_dir}"
  local link_path="${parent_dir}/qwen4-worker"
  if [ -d "${link_path}" ] && [ ! -L "${link_path}" ]; then
    echo "[install-global] WARN: ${link_path} exists as a real directory; skipping (${label})." >&2
    return 0
  fi
  ln -sfn "${SKILL_SRC}" "${link_path}"
  echo "[install-global] Linked skill : ${link_path} -> ${SKILL_SRC} (${label})"
}

install_skill_link "${HOME}/.gemini/config/skills" "Antigravity CLI"
install_skill_link "${HOME}/.claude/skills" "Claude Code CLI"
install_skill_link "${HOME}/.config/opencode/skills" "OpenCode CLI"

echo ""
echo "[install-global] Done! Verify with:"
echo "  qwen4-worker --help"
echo "  qwen4-worker where"
