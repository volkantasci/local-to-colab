#!/usr/bin/env python3
"""
One-Command Remote Google Colab Orchestrator powered by official `google-colab-cli`.

Eliminates manual browser notebook upload and manual `.env` copy-paste:
  - `python3 scripts/colab_remote.py up [--profile pro-l4-24gb] [--session qwen4-worker]`
      1. Allocates (or reuses) a Colab GPU session matching the profile in `config/profiles.yaml`.
      2. Uploads `config/profiles.yaml` and `colab/auth_compat_proxy.py` to `/content/qwen4_runtime/`.
      3. Executes `colab/remote_bootstrap.py` remotely via `colab exec`.
      4. Captures the live `https://*.trycloudflare.com` endpoint, updates local `.env` automatically,
         restarts the persistent Podman worker container, and verifies end-to-end `/health`.
  - `python3 scripts/colab_remote.py status` : Check Colab session state + local worker health.
  - `python3 scripts/colab_remote.py logs`   : Tail remote backend/proxy/cloudflared logs.
  - `python3 scripts/colab_remote.py down`   : Stop & release the billable Colab GPU VM cleanly.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
ENV_FILE = ROOT_DIR / ".env"
PROFILES_FILE = ROOT_DIR / "config" / "profiles.yaml"
PROXY_FILE = ROOT_DIR / "colab" / "auth_compat_proxy.py"
BOOTSTRAP_FILE = ROOT_DIR / "colab" / "remote_bootstrap.py"

PROFILE_TO_COLAB_GPU: dict[str, tuple[str, bool]] = {
    "free-t4-16gb": ("T4", False),
    "pro-l4-24gb": ("L4", False),
    "pro-a100-40gb": ("A100", False),
    "ultra-a100-80gb": ("A100", True),
}


def find_colab_bin() -> str:
    found = shutil.which("colab")
    if found:
        return found
    candidate = Path.home() / ".local" / "bin" / "colab"
    if candidate.exists():
        return str(candidate)
    raise SystemExit(
        "ERROR: `colab` CLI not found. Install it with: uv tool install google-colab-cli"
    )


def load_env(path: Path) -> dict[str, str]:
    env: dict[str, str] = {}
    if not path.exists():
        return env
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        v = v.strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in ("'", '"'):
            v = v[1:-1]
        env[k.strip()] = v
    return env


def upsert_env_vars(path: Path, updates: dict[str, str]) -> None:
    if not path.exists():
        example = ROOT_DIR / ".env.example"
        lines = example.read_text(encoding="utf-8").splitlines() if example.exists() else []
    else:
        lines = path.read_text(encoding="utf-8").splitlines()

    remaining = dict(updates)
    new_lines: list[str] = []
    for line in lines:
        m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)=", line)
        if m and m.group(1) in remaining:
            key = m.group(1)
            new_lines.append(f"{key}={remaining.pop(key)}")
        else:
            new_lines.append(line)
    for k, v in remaining.items():
        new_lines.append(f"{k}={v}")

    path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")


def run_colab(colab_bin: str, args: list[str], auth_mode: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    cmd = [colab_bin, f"--auth={auth_mode}", *args]
    return subprocess.run(cmd, text=True, capture_output=True, check=check)


def session_exists(colab_bin: str, session: str, auth_mode: str) -> bool:
    proc = run_colab(colab_bin, ["status", "-s", session], auth_mode, check=False)
    return proc.returncode == 0


def cmd_up(args: argparse.Namespace) -> int:
    colab_bin = find_colab_bin()
    env = load_env(ENV_FILE)
    profile = args.profile or env.get("COLAB_PROFILE") or "pro-l4-24gb"
    if profile not in PROFILE_TO_COLAB_GPU:
        raise SystemExit(
            f"Unsupported profile '{profile}'. Choose one of: {', '.join(PROFILE_TO_COLAB_GPU)}"
        )
    gpu, high_mem = PROFILE_TO_COLAB_GPU[profile]
    session = args.session

    api_key = env.get("COLAB_API_KEY", "").strip()
    if not api_key or "replace-with" in api_key or len(api_key) < 16:
        api_key = "qwen4_" + secrets.token_urlsafe(36)
        upsert_env_vars(ENV_FILE, {"COLAB_API_KEY": api_key})
        print("[colab-remote] Generated new 256-bit COLAB_API_KEY and saved to .env.")

    if args.recreate and session_exists(colab_bin, session, args.auth):
        print(f"[colab-remote] Recreating session '{session}' (stopping existing VM)...")
        run_colab(colab_bin, ["stop", "-s", session], args.auth, check=False)

    if not session_exists(colab_bin, session, args.auth):
        new_args = ["new", "-s", session, "--gpu", gpu]
        if high_mem:
            new_args.append("--high-mem")
        print(f"[colab-remote] Provisioning Colab GPU runtime: session={session} gpu={gpu} high_mem={high_mem} ...")
        proc = subprocess.run([colab_bin, f"--auth={args.auth}", *new_args], text=True)
        if proc.returncode != 0:
            raise SystemExit(
                f"Failed to provision Colab GPU session (exit={proc.returncode}). "
                "If unauthenticated, run `colab sessions` once to complete Google OAuth login."
            )
    else:
        print(f"[colab-remote] Reusing active Colab session '{session}'.")

    # Ensure remote directory exists and upload profiles + proxy
    print("[colab-remote] Uploading profiles.yaml and auth_compat_proxy.py ...")
    subprocess.run(
        [colab_bin, f"--auth={args.auth}", "exec", "-s", session, "--timeout", "60"],
        input="from pathlib import Path; Path('/content/qwen4_runtime').mkdir(parents=True, exist_ok=True)\n",
        text=True,
        check=True,
    )
    subprocess.run(
        [colab_bin, f"--auth={args.auth}", "upload", "-s", session, str(PROFILES_FILE), "/content/qwen4_runtime/profiles.yaml"],
        check=True,
    )
    subprocess.run(
        [colab_bin, f"--auth={args.auth}", "upload", "-s", session, str(PROXY_FILE), "/content/qwen4_runtime/auth_compat_proxy.py"],
        check=True,
    )

    mtp_flag = "0" if args.no_mtp else env.get("COLAB_ENABLE_MTP", "1")
    reasoning_effort = (args.reasoning or env.get("COLAB_REASONING_EFFORT", "low")).strip().lower()

    exec_cmd = [
        colab_bin,
        f"--auth={args.auth}",
        "exec",
        "-s",
        session,
        "--timeout",
        "900",
        "--env",
        f"PROFILE={profile}",
        "--env",
        f"COLAB_API_KEY={api_key}",
        "--env",
        f"USE_VLLM={'1' if args.use_vllm else '0'}",
        "--env",
        f"COLAB_ENABLE_MTP={mtp_flag}",
        "--env",
        f"COLAB_REASONING_EFFORT={reasoning_effort}",
        "-f",
        str(BOOTSTRAP_FILE),
    ]
    if os.environ.get("HF_TOKEN"):
        exec_cmd.extend(["--env", f"HF_TOKEN={os.environ['HF_TOKEN']}"])

    print(f"[colab-remote] Bootstrapping Qwen 4 ({profile}) on Colab session '{session}' (first download takes ~2-4 min)...")
    ready_payload: dict | None = None
    with subprocess.Popen(
        exec_cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    ) as proc:
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            if line.strip().startswith("QWEN4_READY_JSON="):
                ready_payload = json.loads(line.strip().split("=", 1)[1])
        rc = proc.wait()
        if rc != 0:
            raise SystemExit(f"Remote bootstrap failed with exit code {rc}")

    if not ready_payload or not ready_payload.get("base_url"):
        raise SystemExit("Remote bootstrap finished without emitting QWEN4_READY_JSON.")

    upsert_env_vars(
        ENV_FILE,
        {
            "COLAB_PROFILE": str(ready_payload["profile"]),
            "COLAB_API_BASE_URL": str(ready_payload["base_url"]),
            "COLAB_API_KEY": api_key,
            "COLAB_SERVED_MODEL": str(ready_payload["served_model"]),
        },
    )
    print(f"\n[colab-remote] Updated {ENV_FILE} with live endpoint: {ready_payload['base_url']}")
    print("[colab-remote] Restarting persistent Podman worker & verifying health ...")
    subprocess.run([str(ROOT_DIR / "scripts" / "worker.sh"), "restart"], check=True)
    subprocess.run([str(ROOT_DIR / "scripts" / "worker.sh"), "health"], check=True)
    print("\n[colab-remote] Ready! Run `make smoke-test` or dispatch tasks via `scripts/dispatch.py`.")
    print(f"[colab-remote] When finished, release the GPU VM with: make colab-down")
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    colab_bin = find_colab_bin()
    print("=== Colab Sessions ===")
    subprocess.run([colab_bin, f"--auth={args.auth}", "sessions"], check=False)
    print(f"\n=== Session '{args.session}' Detail ===")
    subprocess.run([colab_bin, f"--auth={args.auth}", "status", "-s", args.session], check=False)
    print("\n=== Worker & Endpoint Health ===")
    subprocess.run([str(ROOT_DIR / "scripts" / "worker.sh"), "health"], check=False)
    return 0


def cmd_logs(args: argparse.Namespace) -> int:
    colab_bin = find_colab_bin()
    script = (
        "from pathlib import Path\n"
        f"for name in ('proxy.log', 'backend.log', 'cloudflared.log'):\n"
        "    p = Path('/content/qwen4_runtime/logs') / name\n"
        "    print(f'=== {name} ===')\n"
        f"    print('\\n'.join(p.read_text(errors='ignore').splitlines()[-{args.lines}:]) if p.exists() else '(missing)')\n"
    )
    proc = subprocess.run(
        [colab_bin, f"--auth={args.auth}", "exec", "-s", args.session, "--timeout", "30"],
        input=script,
        text=True,
    )
    return proc.returncode


def cmd_down(args: argparse.Namespace) -> int:
    colab_bin = find_colab_bin()
    print(f"[colab-remote] Stopping Colab session '{args.session}' to stop compute billing ...")
    proc = subprocess.run([colab_bin, f"--auth={args.auth}", "stop", "-s", args.session])
    return proc.returncode


def main() -> int:
    parser = argparse.ArgumentParser(description="Automate Google Colab Qwen 4 runtime via google-colab-cli")
    parser.add_argument("--session", "-s", default="qwen4-worker", help="Colab CLI session name (default: qwen4-worker)")
    parser.add_argument("--auth", choices=("oauth2", "adc"), default="oauth2", help="google-colab-cli auth mode")
    sub = parser.add_subparsers(dest="command", required=True)

    p_up = sub.add_parser("up", help="Provision Colab GPU, boot Qwen 4 stack, update .env, and restart Podman worker")
    p_up.add_argument("--profile", default="", help="Profile from config/profiles.yaml (default: COLAB_PROFILE in .env)")
    p_up.add_argument(
        "--reasoning",
        choices=("xhigh", "high", "low", "off", "auto"),
        default="",
        help="Qwen 4 worker reasoning effort (default: COLAB_REASONING_EFFORT in .env or 'low')",
    )
    p_up.add_argument("--no-mtp", action="store_true", help="Disable built-in MTP speculative decoding")
    p_up.add_argument("--use-vllm", action="store_true", help="Use vLLM FP8 backend (ultra-a100-80gb only)")
    p_up.add_argument("--recreate", action="store_true", help="Stop and recreate the Colab session from scratch")

    sub.add_parser("status", help="Show active Colab sessions and worker health")
    p_logs = sub.add_parser("logs", help="Tail remote Colab inference/proxy/tunnel logs")
    p_logs.add_argument("-n", "--lines", type=int, default=40)
    sub.add_parser("down", help="Stop and release the remote Colab GPU VM")

    args = parser.parse_args()
    if args.command == "up":
        return cmd_up(args)
    if args.command == "status":
        return cmd_status(args)
    if args.command == "logs":
        return cmd_logs(args)
    if args.command == "down":
        return cmd_down(args)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
