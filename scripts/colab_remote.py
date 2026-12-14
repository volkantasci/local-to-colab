#!/usr/bin/env python3
"""
One-Command Remote Google Colab Orchestrator powered by official `google-colab-cli`.

Supports layered configuration with strict precedence:
  CLI flags (`--profile`, `--gpu`, `--quant`, `--ctx-size`, `--reasoning`, ...)
    > `.env` settings
    > `config/profiles.yaml` defaults

Subcommands:
  - `up`     : Provision Colab GPU, boot Qwen 4 stack with overrides, update .env & restart Podman worker
  - `config` : Inspect (`show`), update (`set KEY=VALUE`), reset (`reset`), or launch interactive TUI
  - `status` : Show active Colab sessions, guard state, local worker health & last termination reason
  - `logs`   : Tail remote Colab backend/proxy/cloudflared logs
  - `guard`  : Host-side keepalive (10-min Colab kernel heartbeat) + real idle `colab stop`
  - `down`   : Stop & release the billable Colab GPU VM cleanly (also stops the guard)
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import secrets
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
ENV_FILE = ROOT_DIR / ".env"
PROFILES_FILE = ROOT_DIR / "config" / "profiles.yaml"
PROXY_FILE = ROOT_DIR / "colab" / "auth_compat_proxy.py"
BOOTSTRAP_FILE = ROOT_DIR / "colab" / "remote_bootstrap.py"

# Local lifecycle/audit logs. `logs/` is gitignored.
LOGS_DIR = ROOT_DIR / "logs"
SESSION_LOG = LOGS_DIR / "colab_sessions.jsonl"
GUARD_LOG = LOGS_DIR / "colab_guard.log"
GUARD_PID_FILE = LOGS_DIR / "colab_guard.pid"

sys.path.insert(0, str(SCRIPT_DIR))
import colab_config  # noqa: E402
import local_bridge  # noqa: E402
import opencode_setup  # noqa: E402


TRANSIENT_CAPACITY_MARKERS = (
    "http 503",
    "temporarily unavailable",
    "capacity for this runtime",
    "no backend available",
    "cannot currently connect to a gpu",
    "resource exhausted",
    "http 429",
    "too many requests",
    "service unavailable",
)

NON_RETRYABLE_AUTH_MARKERS = (
    "unauthenticated",
    "oauth",
    "http 401",
    "http 403",
    "invalid_grant",
    "permission denied",
)


def is_transient_capacity_error(output: str) -> bool:
    """Return True when `colab new` failed due to temporary GPU capacity / 503 / 429 availability."""
    low = (output or "").lower()
    if any(m in low for m in NON_RETRYABLE_AUTH_MARKERS):
        return False
    return any(m in low for m in TRANSIENT_CAPACITY_MARKERS)


def provision_colab_session(
    colab_bin: str,
    auth_mode: str,
    session: str,
    gpu: str,
    high_mem: bool,
    *,
    retries: int = 5,
    wait_seconds: float = 20.0,
    max_wait_seconds: float = 60.0,
    sleep_fn: Any = time.sleep,
) -> None:
    """Provision a Colab GPU runtime, retrying transient HTTP 503 capacity errors with bounded backoff."""
    attempts = max(1, int(retries))
    base_wait = max(1.0, float(wait_seconds))
    new_args = ["new", "-s", session, "--gpu", gpu]
    if high_mem:
        new_args.append("--high-mem")
    cmd = [colab_bin, f"--auth={auth_mode}", *new_args]

    last_rc = 1
    last_out = ""
    for attempt in range(1, attempts + 1):
        suffix = f" (attempt {attempt}/{attempts})" if attempts > 1 else ""
        print(
            f"[colab-remote] Provisioning Colab GPU runtime: session={session} gpu={gpu} high_mem={high_mem}{suffix} ...",
            flush=True,
        )
        proc = subprocess.run(cmd, text=True, capture_output=True)
        if proc.stdout:
            sys.stdout.write(proc.stdout)
            sys.stdout.flush()
        if proc.stderr:
            sys.stderr.write(proc.stderr)
            sys.stderr.flush()
        if proc.returncode == 0:
            return
        last_rc = proc.returncode
        last_out = (proc.stdout or "") + "\n" + (proc.stderr or "")
        if not is_transient_capacity_error(last_out):
            raise SystemExit(
                f"Failed to provision Colab GPU session (exit={last_rc}). "
                "If unauthenticated, run `colab sessions` once to complete Google OAuth login."
            )
        if attempt < attempts:
            wait = min(base_wait * attempt, max_wait_seconds)
            print(
                f"[colab-remote] Temporary Colab {gpu} capacity error (attempt {attempt}/{attempts}); "
                f"waiting {wait:.0f}s before retry ...",
                flush=True,
            )
            sleep_fn(wait)

    raise SystemExit(
        f"Colab {gpu} capacity remained unavailable after {attempts} attempt(s) (exit={last_rc}). "
        "Retry later, raise --provision-retries, or switch accelerator (e.g. `qwen4-worker up --profile pro-l4-24gb`)."
    )


def _run_with_retry(
    cmd: list[str],
    *,
    input_text: str | None = None,
    attempts: int = 4,
    backoff_seconds: float = 3.0,
    label: str = "colab command",
) -> subprocess.CompletedProcess[str]:
    """Retry transient Colab WebSocket/connection drops right after VM provisioning."""
    last_proc: subprocess.CompletedProcess[str] | None = None
    for attempt in range(1, attempts + 1):
        proc = subprocess.run(
            cmd,
            input=input_text,
            text=True,
            capture_output=True,
        )
        if proc.returncode == 0:
            if proc.stdout:
                sys.stdout.write(proc.stdout)
            return proc
        last_proc = proc
        if attempt < attempts:
            wait = backoff_seconds * attempt
            print(
                f"[colab-remote] {label} failed (attempt {attempt}/{attempts}, exit={proc.returncode}); "
                f"retrying in {wait:.0f}s ...",
                flush=True,
            )
            time.sleep(wait)
    assert last_proc is not None
    if last_proc.stdout:
        sys.stdout.write(last_proc.stdout)
    if last_proc.stderr:
        sys.stderr.write(last_proc.stderr)
    raise subprocess.CalledProcessError(last_proc.returncode, cmd, last_proc.stdout, last_proc.stderr)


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


def run_colab(colab_bin: str, args: list[str], auth_mode: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    cmd = [colab_bin, f"--auth={auth_mode}", *args]
    return subprocess.run(cmd, text=True, capture_output=True, check=check)


def get_session_hardware(colab_bin: str, session: str, auth_mode: str) -> tuple[bool, str, str]:
    """Return (exists, gpu_name_upper, shape_name) parsed from `colab status -s <session>`."""
    proc = run_colab(colab_bin, ["status", "-s", session], auth_mode, check=False)
    if proc.returncode != 0:
        return (False, "", "")
    out = (proc.stdout or "") + "\n" + (proc.stderr or "")
    hw_match = __import__("re").search(r"Hardware:\s*([A-Za-z0-9_-]+)", out)
    shape_match = __import__("re").search(r"Shape:\s*([A-Za-z0-9_-]+)", out)
    gpu = hw_match.group(1).upper() if hw_match else ""
    shape = shape_match.group(1) if shape_match else ""
    return (True, gpu, shape)


def session_exists(colab_bin: str, session: str, auth_mode: str) -> bool:
    exists, _, _ = get_session_hardware(colab_bin, session, auth_mode)
    return exists


def print_config_table(eff: colab_config.EffectiveColabConfig) -> None:
    est = colab_config.estimate_vram_and_speed(eff)
    preview = colab_config.build_cli_preview(eff)
    try:
        from rich.console import Console
        from rich.panel import Panel
        from rich.table import Table

        console = Console()
        table = Table(title="Effective Colab Qwen 4 Configuration (CLI > .env > profiles.yaml)", show_lines=False)
        table.add_column("Setting", style="cyan", no_wrap=True)
        table.add_column("Value", style="bold white")
        table.add_column("Source", style="magenta")

        rows = [
            ("profile", eff.profile),
            ("gpu", f"{eff.gpu} (high_mem={eff.high_mem})"),
            ("engine", "vLLM (FP8)" if eff.use_vllm else "llama-server (CUDA 12.8)"),
            ("quant", "Qwen4-35B-A3B-FP8" if eff.use_vllm else eff.quant),
            ("ctx_size", f"{eff.ctx_size} (unified KV shared across {eff.parallel} slot(s))"),
            ("parallel", str(eff.parallel)),
            ("batch_size / ubatch_size", f"{eff.batch_size} / {eff.ubatch_size}"),
            ("lazy_mode", eff.lazy_mode),
            ("cache_kv", eff.cache_kv),
            (
                "speculative",
                f"dflash2 ({eff.dflash_file}, draft_n_max={eff.mtp_draft_max})"
                if (eff.enable_mtp and eff.spec_mode == "dflash2")
                else (f"mtp (built-in, draft_n_max={eff.mtp_draft_max})" if (eff.enable_mtp and eff.spec_mode != "off") else "OFF"),
            ),
            (
                "moe_cache",
                f"n_cpu_moe={eff.n_cpu_moe}, cache={eff.moe_cache_mib} MiB"
                + (f", cpu_share={eff.moe_cache_cpu_share}" if eff.moe_cache_cpu_share is not None else "")
                if (eff.n_cpu_moe > 0 or eff.moe_cache_mib > 0)
                else "OFF (100% GPU experts)",
            ),
            (
                "vision (mmproj)",
                f"ON ({eff.mmproj_file}, {'GPU' if eff.mmproj_offload else 'CPU / 0 VRAM'})"
                if eff.vision
                else "OFF (text-only; enable via --vision)",
            ),
            ("reasoning_effort", eff.reasoning_effort),
            ("sampling", f"temp={eff.temp}, top_p={eff.top_p}, top_k={eff.top_k}, presence_penalty={eff.presence_penalty}"),
            ("idle_timeout", f"{eff.idle_timeout_minutes} min (auto-stop)" if eff.idle_timeout_minutes > 0 else "disabled (0)"),
            ("session", eff.session),
        ]
        source_keys = [
            "profile", "gpu", "use_vllm", "quant", "ctx_size", "parallel", "batch_size",
            "lazy_mode", "cache_kv", "spec_mode", "moe_cache_mib", "vision", "reasoning_effort", "temp", "idle_timeout_minutes", "session",
        ]
        for (label, val), sk in zip(rows, source_keys):
            src = eff.sources.get(sk, "profile")
            src_style = {"cli": "[bold yellow]cli[/]", ".env": "[green].env[/]", "profile": "[dim]profile[/]"}.get(src, src)
            table.add_row(label, val, src_style)

        console.print(table)
        vram_color = {"SAFE": "green", "TIGHT": "yellow", "OOM_RISK": "bold red"}[est["status"]]
        summary = (
            f"Target GPU   : [bold]{est['gpu_label']}[/]\n"
            f"Est. VRAM    : [{vram_color}]{est['estimated_vram_gb']:.2f} / {est['usable_vram_gb']:.1f} GiB "
            f"(headroom {est['headroom_gb']:+.2f} GiB — {est['status']})[/]\n"
            f"Est. Speed   : [bold cyan]{est['est_tps_range']}[/]\n"
            f"CLI Command  : [dim]{preview}[/]"
        )
        if est["ram_warning"]:
            summary += f"\n[bold yellow]RAM Warning  : {est['ram_warning']}[/]"
        console.print(Panel(summary, title="Hardware Budget & Speed Estimate", border_style=vram_color))
    except ImportError:
        print(json.dumps({"config": eff.to_env_overrides(), "estimate": est, "cli": preview}, indent=2))


def extract_cli_overrides(args: argparse.Namespace) -> dict[str, Any]:
    ov: dict[str, Any] = {}
    mapping = [
        ("profile", "profile"),
        ("gpu", "gpu"),
        ("high_mem", "high_mem"),
        ("quant", "quant"),
        ("ctx_size", "ctx_size"),
        ("parallel", "parallel"),
        ("batch_size", "batch_size"),
        ("ubatch_size", "ubatch_size"),
        ("lazy_mode", "lazy_mode"),
        ("cache_kv", "cache_kv"),
        ("enable_mtp", "enable_mtp"),
        ("spec_mode", "spec_mode"),
        ("dflash_file", "dflash_file"),
        ("mtp_draft_max", "mtp_draft_max"),
        ("n_cpu_moe", "n_cpu_moe"),
        ("moe_cache_mib", "moe_cache_mib"),
        ("moe_cache_cpu_share", "moe_cache_cpu_share"),
        ("reasoning", "reasoning_effort"),
        ("temp", "temp"),
        ("top_p", "top_p"),
        ("top_k", "top_k"),
        ("presence_penalty", "presence_penalty"),
        ("use_vllm", "use_vllm"),
        ("vision", "vision"),
        ("mmproj_file", "mmproj_file"),
        ("mmproj_offload", "mmproj_offload"),
        ("session", "session"),
        ("idle_timeout", "idle_timeout_minutes"),
    ]
    for attr, key in mapping:
        val = getattr(args, attr, None)
        if val is not None and val != "":
            ov[key] = val
    return ov


def flush_local_dns_cache() -> bool:
    """Best-effort systemd-resolved cache flush for freshly created quick-tunnel hostnames."""
    if os.environ.get("QWEN4_DISABLE_DNS_FLUSH", "").strip() in ("1", "true", "yes"):
        return False
    if shutil.which("resolvectl") is None:
        return False
    try:
        proc = subprocess.run(
            ["resolvectl", "flush-caches"],
            text=True,
            capture_output=True,
        )
    except OSError:
        return False
    return proc.returncode == 0


def run_worker_health_with_retry(
    *,
    attempts: int = 6,
    delay: float = 10.0,
    flush_dns: bool = True,
) -> tuple[bool, str]:
    """Run `worker.sh health`, retrying briefly while a fresh quick-tunnel DNS record propagates.

    A single best-effort `resolvectl flush-caches` is attempted after the first failure
    (disable with QWEN4_DISABLE_DNS_FLUSH=1). Returns (ok, combined_output); never raises
    on a failing health check so callers can print a clean hint instead of a traceback.
    """
    cmd = [str(ROOT_DIR / "scripts" / "worker.sh"), "health"]
    last_output = ""
    dns_flushed = False
    for attempt in range(1, max(1, attempts) + 1):
        proc = subprocess.run(cmd, text=True, capture_output=True)
        last_output = (proc.stdout or "") + (proc.stderr or "")
        if proc.returncode == 0:
            return True, last_output
        if attempt < attempts:
            if flush_dns and not dns_flushed:
                dns_flushed = True
                if flush_local_dns_cache():
                    print(
                        "[colab-remote] Flushed local DNS cache (systemd-resolved); retrying health ...",
                        flush=True,
                    )
            print(
                f"[colab-remote] Health check not ready (attempt {attempt}/{attempts}); "
                f"retrying in {delay:.0f}s ...",
                flush=True,
            )
            time.sleep(max(0.0, delay))
    return False, last_output


def print_health_failure_hint(session: str) -> None:
    print(
        "\n[colab-remote] Remote Qwen 4 is READY, but the local health check failed.\n"
        "[colab-remote] This is usually a stale local DNS cache for a newly created quick-tunnel\n"
        "[colab-remote] hostname, or a temporary tunnel propagation delay. Try:\n"
        "[colab-remote]     resolvectl flush-caches 2>/dev/null || true\n"
        "[colab-remote]     qwen4-worker health\n"
        "[colab-remote]     qwen4-worker reconnect   # if the tunnel itself is dead\n"
        f"[colab-remote] The Colab session '{session}' remains alive; the guard (if started)\n"
        "[colab-remote] keeps it warm. Use `qwen4-worker down` to release the GPU.\n",
        file=sys.stderr,
    )


def cmd_up(args: argparse.Namespace) -> int:
    env_file = Path(args.env_file)
    cli_overrides = extract_cli_overrides(args)
    eff = colab_config.resolve_config(cli_overrides=cli_overrides, env_path=env_file, profiles_path=PROFILES_FILE)

    print_config_table(eff)

    if args.save:
        colab_config.upsert_env_vars(env_file, eff.to_env_overrides(), source="up-save")
        print(f"[colab-remote] Saved effective overrides to {env_file}")

    if args.dry_run:
        print("[colab-remote][DRY-RUN] Config validated. No Colab GPU allocated.")
        return 0

    colab_bin = find_colab_bin()
    env = colab_config.load_env_file(env_file)
    api_key = env.get("COLAB_API_KEY", "").strip()
    if not api_key or "replace-with" in api_key or len(api_key) < 16:
        api_key = "qwen4_" + secrets.token_urlsafe(36)
        colab_config.upsert_env_vars(env_file, {"COLAB_API_KEY": api_key}, source="up-generate-key")
        print("[colab-remote] Generated new 256-bit COLAB_API_KEY and saved to .env.")

    session = eff.session
    exists, active_gpu, active_shape = get_session_hardware(colab_bin, session, args.auth)
    needs_switch = False
    if exists:
        if active_gpu and active_gpu != eff.gpu.upper():
            print(
                f"[colab-remote] Active session '{session}' has GPU={active_gpu}, "
                f"but requested GPU={eff.gpu}. Switching Colab VM automatically ..."
            )
            needs_switch = True
        elif eff.high_mem and active_shape and "high" not in active_shape.lower() and eff.gpu in ("A100", "T4"):
            print(
                f"[colab-remote] Active session '{session}' has Shape={active_shape}, "
                f"but high_mem=True was requested. Recreating Colab VM ..."
            )
            needs_switch = True

    if exists and (args.recreate or needs_switch):
        print(f"[colab-remote] Stopping existing session '{session}' before provisioning {eff.gpu} ...")
        run_colab(colab_bin, ["stop", "-s", session], args.auth, check=False)
        exists = False

    if not exists:
        provision_retries = (
            args.provision_retries
            if args.provision_retries is not None
            else int(env.get("COLAB_PROVISION_RETRIES", "5") or 5)
        )
        provision_wait = (
            args.provision_wait
            if args.provision_wait is not None
            else float(env.get("COLAB_PROVISION_WAIT_SECONDS", "20") or 20)
        )
        provision_colab_session(
            colab_bin,
            args.auth,
            session,
            eff.gpu,
            eff.high_mem,
            retries=provision_retries,
            wait_seconds=provision_wait,
        )
        # Allow freshly provisioned Jupyter kernel WebSocket (iopub) a moment to stabilize
        time.sleep(3)
    else:
        print(f"[colab-remote] Reusing active Colab session '{session}' (GPU={active_gpu or eff.gpu}).")

    print("[colab-remote] Uploading profiles.yaml and auth_compat_proxy.py ...")
    _run_with_retry(
        [colab_bin, f"--auth={args.auth}", "exec", "-s", session, "--timeout", "60"],
        input_text="from pathlib import Path; Path('/content/qwen4_runtime').mkdir(parents=True, exist_ok=True)\n",
        label="create /content/qwen4_runtime",
    )
    _run_with_retry(
        [colab_bin, f"--auth={args.auth}", "upload", "-s", session, str(PROFILES_FILE), "/content/qwen4_runtime/profiles.yaml"],
        label="upload profiles.yaml",
    )
    _run_with_retry(
        [colab_bin, f"--auth={args.auth}", "upload", "-s", session, str(PROXY_FILE), "/content/qwen4_runtime/auth_compat_proxy.py"],
        label="upload auth_compat_proxy.py",
    )

    remote_env = {
        "PROFILE": eff.profile,
        "COLAB_API_KEY": api_key,
        "USE_VLLM": "1" if eff.use_vllm else "0",
        "COLAB_QUANT": eff.quant,
        "COLAB_CTX_SIZE": str(eff.ctx_size),
        "COLAB_PARALLEL": str(eff.parallel),
        "COLAB_BATCH_SIZE": str(eff.batch_size),
        "COLAB_UBATCH_SIZE": str(eff.ubatch_size),
        "COLAB_LAZY_MODE": eff.lazy_mode,
        "COLAB_CACHE_KV": eff.cache_kv,
        "COLAB_ENABLE_MTP": "1" if eff.enable_mtp else "0",
        "COLAB_SPEC_MODE": eff.spec_mode,
        "COLAB_DFLASH_FILE": eff.dflash_file,
        "COLAB_MTP_DRAFT_MAX": str(eff.mtp_draft_max),
        "COLAB_N_CPU_MOE": str(eff.n_cpu_moe),
        "COLAB_MOE_CACHE_MIB": str(eff.moe_cache_mib),
        "COLAB_REASONING_EFFORT": eff.reasoning_effort,
        "COLAB_TEMP": str(eff.temp),
        "COLAB_TOP_P": str(eff.top_p),
        "COLAB_TOP_K": str(eff.top_k),
        "COLAB_PRESENCE_PENALTY": str(eff.presence_penalty),
        "COLAB_VISION": "1" if eff.vision else "0",
        "COLAB_MMPROJ_FILE": eff.mmproj_file,
        "COLAB_MMPROJ_OFFLOAD": "1" if eff.mmproj_offload else "0",
    }
    if eff.moe_cache_cpu_share is not None:
        remote_env["COLAB_MOE_CACHE_CPU_SHARE"] = str(eff.moe_cache_cpu_share)
    if os.environ.get("HF_TOKEN"):
        remote_env["HF_TOKEN"] = os.environ["HF_TOKEN"]
    if eff.idle_timeout_minutes > 0:
        remote_env["COLAB_IDLE_TIMEOUT_MINUTES"] = str(eff.idle_timeout_minutes)
    else:
        idle_timeout = env.get("COLAB_IDLE_TIMEOUT_MINUTES", "").strip()
        if idle_timeout:
            remote_env["COLAB_IDLE_TIMEOUT_MINUTES"] = idle_timeout
    if env.get("CLOUDFLARE_TUNNEL_TOKEN") and env.get("CLOUDFLARE_TUNNEL_URL"):
        remote_env["CLOUDFLARE_TUNNEL_TOKEN"] = env["CLOUDFLARE_TUNNEL_TOKEN"]
        remote_env["CLOUDFLARE_TUNNEL_URL"] = env["CLOUDFLARE_TUNNEL_URL"]

    exec_cmd = [colab_bin, f"--auth={args.auth}", "exec", "-s", session, "--timeout", "900"]
    for k, v in remote_env.items():
        exec_cmd.extend(["--env", f"{k}={v}"])
    exec_cmd.extend(["-f", str(BOOTSTRAP_FILE)])

    print(f"[colab-remote] Bootstrapping Qwen 4 ({eff.profile} / {eff.quant}) on Colab session '{session}' ...")
    ready_payload: dict | None = None
    max_boot_attempts = 3
    for boot_attempt in range(1, max_boot_attempts + 1):
        captured_tail: list[str] = []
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
                captured_tail.append(line)
                if len(captured_tail) > 40:
                    captured_tail.pop(0)
                if line.strip().startswith("QWEN4_READY_JSON="):
                    ready_payload = json.loads(line.strip().split("=", 1)[1])
            rc = proc.wait()
        if rc == 0 and ready_payload:
            break
        tail_str = "".join(captured_tail)
        is_conn_drop = "Connection was lost" in tail_str or "WebSocket" in tail_str
        if is_conn_drop and boot_attempt < max_boot_attempts:
            wait_s = boot_attempt * 5
            print(
                f"\n[colab-remote] Colab WebSocket dropped during bootstrap (attempt {boot_attempt}/{max_boot_attempts}); "
                f"resuming in {wait_s}s (cached downloads will be reused) ...",
                flush=True,
            )
            time.sleep(wait_s)
            continue
        if rc != 0:
            raise SystemExit(f"Remote bootstrap failed with exit code {rc}")

    if not ready_payload or not ready_payload.get("base_url"):
        raise SystemExit("Remote bootstrap finished without emitting QWEN4_READY_JSON.")

    colab_config.upsert_env_vars(
        env_file,
        {
            "COLAB_PROFILE": str(ready_payload["profile"]),
            "COLAB_API_BASE_URL": str(ready_payload["base_url"]),
            "COLAB_API_KEY": api_key,
            "COLAB_SERVED_MODEL": str(ready_payload["served_model"]),
        },
        source="up-ready",
    )
    print(f"\n[colab-remote] Updated {env_file} with live endpoint: {ready_payload['base_url']}")
    bridge_res = local_bridge.ensure_bridge_running(env_file)
    if bridge_res.get("ok"):
        print(f"[colab-remote] Fixed local loopback bridge ready: {bridge_res['url']} (OpenAI: {bridge_res['url']}/v1)")
    try:
        opencode_setup.sync_qwen_worker_route(env_file, target="colab")
    except Exception as exc:
        print(f"[colab-remote][WARN] Could not sync OpenCode qwen-worker route: {exc}", file=sys.stderr)
    append_session_event(
        {
            "event": "up.ready",
            "session": session,
            "profile": str(ready_payload.get("profile", eff.profile)),
            "gpu": str(ready_payload.get("gpu", eff.gpu)),
            "base_url": str(ready_payload.get("base_url", "")),
        }
    )
    print("[colab-remote] Restarting persistent Podman worker & verifying health ...")
    subprocess.run([str(ROOT_DIR / "scripts" / "worker.sh"), "restart"], check=True)
    if getattr(args, "guard", False):
        start_guard_daemon(
            env_file,
            session,
            args.auth,
            interval=int(env.get("COLAB_GUARD_INTERVAL_SECONDS", "600") or 600),
            idle_timeout=eff.idle_timeout_minutes,
            max_hours=float(env.get("COLAB_GUARD_MAX_HOURS", "12") or 12),
            idle_timeout_explicit=False,
        )
    health_ok, health_output = run_worker_health_with_retry()
    if not health_ok:
        print_health_failure_hint(session)
        if health_output.strip():
            print("\n--- last health output ---", file=sys.stderr)
            print(health_output[-3000:], file=sys.stderr)
        return 1
    print(health_output)
    print("\n[colab-remote] Ready! Run `qwen4-worker smoke-test` or dispatch tasks.")
    print("[colab-remote] When finished, release the GPU VM with: qwen4-worker down")
    return 0


def cmd_config(args: argparse.Namespace) -> int:
    env_file = Path(args.env_file)
    action = args.config_action

    if action == "show":
        eff = colab_config.resolve_config(env_path=env_file, profiles_path=PROFILES_FILE)
        print_config_table(eff)
        return 0

    if action == "apply":
        eff = colab_config.resolve_config(env_path=env_file, profiles_path=PROFILES_FILE)
        res = colab_config.apply_live_config(env_file, eff)
        if res["ok"]:
            idle_label = f"{eff.idle_timeout_minutes} min" if eff.idle_timeout_minutes > 0 else "disabled"
            print(
                f"[colab-config] Applied LIVE to running Colab proxy (zero downtime): "
                f"idle_timeout={idle_label}, reasoning_effort={eff.reasoning_effort}"
            )
            return 0
        print(f"[colab-config] Could not apply live (Colab offline or unreachable): {res['reason']}", file=sys.stderr)
        return 1

    if action == "reset":
        colab_config.reset_env_overrides(env_file, profile=args.profile or None, source="config-reset")
        eff = colab_config.resolve_config(env_path=env_file, profiles_path=PROFILES_FILE)
        print(f"[colab-config] Reset Colab overrides in {env_file} to profile '{eff.profile}' defaults.")
        print_config_table(eff)
        return 0

    if action == "set":
        if not args.pairs:
            raise SystemExit("Usage: qwen4-worker config set KEY=VALUE [KEY2=VALUE2 ...]")
        updates: dict[str, str] = {}
        alias_map = {
            "profile": "COLAB_PROFILE",
            "gpu": "COLAB_GPU",
            "high_mem": "COLAB_HIGH_MEM",
            "quant": "COLAB_QUANT",
            "ctx_size": "COLAB_CTX_SIZE",
            "ctx": "COLAB_CTX_SIZE",
            "parallel": "COLAB_PARALLEL",
            "batch_size": "COLAB_BATCH_SIZE",
            "ubatch_size": "COLAB_UBATCH_SIZE",
            "lazy_mode": "COLAB_LAZY_MODE",
            "cache_kv": "COLAB_CACHE_KV",
            "enable_mtp": "COLAB_ENABLE_MTP",
            "mtp": "COLAB_ENABLE_MTP",
            "spec": "COLAB_SPEC_MODE",
            "spec_mode": "COLAB_SPEC_MODE",
            "dflash_file": "COLAB_DFLASH_FILE",
            "mtp_draft_max": "COLAB_MTP_DRAFT_MAX",
            "n_cpu_moe": "COLAB_N_CPU_MOE",
            "moe_cache": "COLAB_MOE_CACHE_MIB",
            "moe_cache_mib": "COLAB_MOE_CACHE_MIB",
            "moe_cache_cpu_share": "COLAB_MOE_CACHE_CPU_SHARE",
            "reasoning": "COLAB_REASONING_EFFORT",
            "reasoning_effort": "COLAB_REASONING_EFFORT",
            "temp": "COLAB_TEMP",
            "top_p": "COLAB_TOP_P",
            "top_k": "COLAB_TOP_K",
            "presence_penalty": "COLAB_PRESENCE_PENALTY",
            "use_vllm": "COLAB_USE_VLLM",
            "vision": "COLAB_VISION",
            "mmproj_file": "COLAB_MMPROJ_FILE",
            "mmproj_offload": "COLAB_MMPROJ_OFFLOAD",
            "session": "COLAB_SESSION",
            "idle": "COLAB_IDLE_TIMEOUT_MINUTES",
            "idle_timeout": "COLAB_IDLE_TIMEOUT_MINUTES",
            "idle_timeout_minutes": "COLAB_IDLE_TIMEOUT_MINUTES",
        }
        for pair in args.pairs:
            if "=" not in pair:
                raise SystemExit(f"Invalid assignment '{pair}'. Expected KEY=VALUE.")
            raw_k, val = pair.split("=", 1)
            k = raw_k.strip()
            env_k = alias_map.get(k.lower(), k.upper())
            if env_k not in colab_config.OVERRIDE_ENV_KEYS:
                raise SystemExit(
                    f"Unsupported config key '{raw_k}'. Allowed keys: {', '.join(sorted(alias_map.keys()))}"
                )
            updates[env_k] = val.strip()

        # Validate merged env before writing to disk
        merged_env = colab_config.load_env_file(env_file)
        if "COLAB_PROFILE" in updates and len(updates) == 1:
            # Switching profile alone clears stale hardware overrides so new profile defaults take effect
            for stale_k in ("COLAB_GPU", "COLAB_HIGH_MEM", "COLAB_QUANT", "COLAB_CTX_SIZE", "COLAB_PARALLEL", "COLAB_BATCH_SIZE", "COLAB_UBATCH_SIZE", "COLAB_LAZY_MODE", "COLAB_CACHE_KV", "COLAB_USE_VLLM", "COLAB_MMPROJ_OFFLOAD", "COLAB_SPEC_MODE", "COLAB_DFLASH_FILE", "COLAB_MTP_DRAFT_MAX", "COLAB_N_CPU_MOE", "COLAB_MOE_CACHE_MIB", "COLAB_MOE_CACHE_CPU_SHARE"):
                merged_env.pop(stale_k, None)
            colab_config.reset_env_overrides(env_file, profile=updates["COLAB_PROFILE"], source="config-set-profile")
        merged_env.update(updates)
        eff = colab_config.resolve_config(env_dict=merged_env, profiles_path=PROFILES_FILE)
        colab_config.upsert_env_vars(env_file, updates, source="config-set")
        print(f"[colab-config] Updated {env_file}: {', '.join(f'{k}={v}' for k, v in updates.items())}")
        if {"COLAB_IDLE_TIMEOUT_MINUTES", "COLAB_REASONING_EFFORT"} & set(updates.keys()):
            live_res = colab_config.apply_live_config(env_file, eff)
            if live_res["ok"]:
                print("[colab-config] Also applied LIVE to running Colab proxy (zero downtime).")
        print_config_table(eff)
        return 0

    return 2


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _ensure_logs_dir() -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)


def append_session_event(event: dict[str, Any]) -> None:
    """Append a structured lifecycle event to logs/colab_sessions.jsonl."""
    _ensure_logs_dir()
    record = {"ts": _utc_now(), **event}
    with SESSION_LOG.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def append_guard_log(message: str) -> None:
    """Human-readable guard log (also mirrored to stdout)."""
    _ensure_logs_dir()
    line = f"{_utc_now()} {message}"
    print(f"[guard] {message}", flush=True)
    with GUARD_LOG.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def _pid_is_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _pid_looks_like_guard(pid: int) -> bool:
    """Guard against PID reuse: only trust a PID whose cmdline is our guard process."""
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return False
    cmdline = raw.replace(b"\0", b" ").decode("utf-8", errors="ignore")
    return "colab_remote.py" in cmdline and "guard" in cmdline


def read_guard_pid() -> int | None:
    if not GUARD_PID_FILE.exists():
        return None
    try:
        pid = int(GUARD_PID_FILE.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None
    if pid > 0 and _pid_is_alive(pid) and _pid_looks_like_guard(pid):
        return pid
    try:
        GUARD_PID_FILE.unlink()
    except OSError:
        pass
    return None


def stop_guard_daemon(*, quiet: bool = False) -> bool:
    """Stop the background guard if it is running. Safe when no guard exists."""
    pid = read_guard_pid()
    if pid is None:
        if not quiet:
            print("[colab-remote] No guard daemon is running.")
        return False
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    for _ in range(30):
        if not _pid_is_alive(pid):
            break
        time.sleep(0.1)
    if _pid_is_alive(pid):
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    try:
        GUARD_PID_FILE.unlink()
    except OSError:
        pass
    if not quiet:
        print(f"[colab-remote] Guard daemon stopped (pid={pid}).")
    return True


def colab_history_dir() -> Path:
    override = os.environ.get("QWEN4_COLAB_HISTORY_DIR", "").strip()
    if override:
        return Path(override)
    return Path.home() / ".config" / "colab-cli" / "history"


def read_session_history(session: str) -> list[dict[str, Any]]:
    """Read the Colab CLI history for a session, returning only small summary fields.

    `session_terminated` with reason "pruned" means the CLI found the backend assignment
    missing; "user_requested" means an explicit `colab stop`. The history lives beside
    ~/.config/colab-cli/sessions.json and survives a pruned VM.
    """
    path = colab_history_dir() / f"{session}.jsonl"
    if not path.exists():
        return []
    events: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        try:
            raw = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(raw, dict):
            continue
        # Never surface `code`/`outputs`: bootstrap history embeds env values such as
        # COLAB_API_KEY. Only lifecycle metadata is safe to display or log.
        events.append(
            {
                "timestamp": raw.get("timestamp", ""),
                "event_type": raw.get("event_type", ""),
                "reason": raw.get("reason", ""),
            }
        )
    return events


def last_session_event(session: str) -> dict[str, Any] | None:
    events = read_session_history(session)
    return events[-1] if events else None


def format_history_event(event: dict[str, Any] | None) -> str:
    if not event:
        return "(no local session history)"
    parts = [str(event.get("timestamp", "?")), str(event.get("event_type", "?"))]
    if event.get("reason"):
        parts.append(f"reason={event['reason']}")
    return " ".join(parts)


def _fetch_remote_health(env: dict[str, str]) -> dict[str, Any]:
    base_url = (env.get("COLAB_API_BASE_URL") or "").strip().rstrip("/")
    api_key = (env.get("COLAB_API_KEY") or "").strip()
    if not base_url or "replace-with" in base_url or not api_key or "replace-with" in api_key:
        return {"ok": False, "reason": "No live Colab endpoint configured in .env"}
    req = urllib.request.Request(
        f"{base_url}/health",
        headers={
            "Authorization": f"Bearer {api_key}",
            "User-Agent": "qwen4-guard/1.0",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
        data = json.loads(raw) if raw.strip() else {}
        if not isinstance(data, dict):
            data = {}
        return {"ok": True, "data": data, "idle_seconds": float(data.get("idle_seconds") or 0.0)}
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError, json.JSONDecodeError, ValueError) as exc:
        return {"ok": False, "reason": str(exc)}


def _session_gone_output(output: str) -> bool:
    low = (output or "").lower()
    return any(
        marker in low
        for marker in (
            "not found",
            "appears to be lost",
            "http 404",
            " 404 ",
            "http 401",
            "unauthenticated",
            "invalid_grant",
        )
    )


def run_guard_heartbeat(colab_bin: str, auth: str, session: str, timeout: int = 45) -> dict[str, Any]:
    """Run a tiny Colab kernel exec to reset the platform's idle/assignment timer.

    The CLI reuses the stored kernel_id (colab_cli/commands/execution.py) and does not
    allocate a new VM, so this is a cheap host-side keepalive.
    """
    script = "print('qwen4 guard heartbeat')\n"
    cmd = [colab_bin, f"--auth={auth}", "exec", "-s", session, "--timeout", str(timeout)]
    try:
        proc = subprocess.run(
            cmd,
            input=script,
            text=True,
            capture_output=True,
            timeout=max(30, int(timeout) + 30),
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "rc": None, "output": "heartbeat timeout", "session_gone": False}
    output = (proc.stdout or "") + "\n" + (proc.stderr or "")
    return {
        "ok": proc.returncode == 0,
        "rc": proc.returncode,
        "output": output[-1200:],
        "session_gone": _session_gone_output(output),
    }


def stop_colab_session(colab_bin: str, auth: str, session: str) -> dict[str, Any]:
    proc = subprocess.run(
        [colab_bin, f"--auth={auth}", "stop", "-s", session],
        text=True,
        capture_output=True,
    )
    output = (proc.stdout or "") + "\n" + (proc.stderr or "")
    return {
        "ok": proc.returncode == 0,
        "rc": proc.returncode,
        "output": output.strip(),
        "not_found": "not found" in output.lower(),
    }


def guard_cycle(
    session: str,
    auth: str,
    *,
    colab_bin: str,
    env: dict[str, str],
    idle_timeout_minutes: int,
    max_hours: float,
    started_at: float,
    env_file: Path | None = None,
) -> dict[str, Any]:
    """One guard iteration: max-lifetime check, idle stop, then keepalive heartbeat."""
    record: dict[str, Any] = {"session": session, "idle_timeout_minutes": idle_timeout_minutes}

    def _flip_opencode_fallback() -> None:
        if env_file is None:
            return
        try:
            res = opencode_setup.sync_qwen_worker_route(env_file, target="openrouter", quiet=True)
            if res.get("changed"):
                append_guard_log(f"opencode qwen-worker switched to fallback: {res.get('model')}")
        except Exception:
            pass

    if max_hours > 0 and (time.monotonic() - started_at) >= max_hours * 3600:
        stop = stop_colab_session(colab_bin, auth, session)
        record.update(event="guard.max_hours_stop", action="max_hours_stop", stop=stop)
        append_session_event(record)
        append_guard_log(f"max lifetime reached ({max_hours}h); stop rc={stop['rc']}")
        _flip_opencode_fallback()
        return record

    if idle_timeout_minutes > 0:
        health = _fetch_remote_health(env)
        record["health"] = health
        if health.get("ok"):
            idle = float(health.get("idle_seconds") or 0.0)
            record["idle_seconds"] = idle
            if idle >= idle_timeout_minutes * 60:
                stop = stop_colab_session(colab_bin, auth, session)
                record.update(event="guard.idle_stop", action="idle_stop", stop=stop)
                append_session_event(record)
                append_guard_log(
                    f"idle={idle:.1f}s >= {idle_timeout_minutes}m; stopped GPU (rc={stop['rc']})"
                )
                _flip_opencode_fallback()
                return record
        else:
            record["health_error"] = health.get("reason", "unknown")
            append_guard_log(f"health unavailable ({record['health_error']}); keepalive continues")

    heartbeat = run_guard_heartbeat(colab_bin, auth, session)
    record["heartbeat"] = heartbeat
    if heartbeat["ok"]:
        record.update(event="guard.heartbeat", action="heartbeat_ok")
        append_session_event(record)
        append_guard_log("heartbeat ok")
    elif heartbeat["session_gone"]:
        last = last_session_event(session)
        record.update(
            event="guard.session_gone",
            action="session_gone",
            last_session_event=last,
        )
        append_session_event(record)
        append_guard_log(
            f"session is gone; last CLI event: {format_history_event(last)}"
        )
        _flip_opencode_fallback()
    else:
        record.update(event="guard.heartbeat_failed", action="heartbeat_failed")
        append_session_event(record)
        append_guard_log(
            f"heartbeat failed rc={heartbeat.get('rc')}: {str(heartbeat.get('output', ''))[-300:]}"
        )
    return record


def build_guard_daemon_command(
    env_file: Path,
    session: str,
    auth: str,
    *,
    interval: int,
    idle_timeout: int,
    max_hours: float,
    idle_timeout_explicit: bool = False,
) -> list[str]:
    """Build the background guard command.

    When the user did not pass an explicit `--idle-timeout`, the child must NOT receive
    one, so it keeps re-reading COLAB_IDLE_TIMEOUT_MINUTES from .env every cycle.
    """
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--env-file",
        str(env_file),
        "--session",
        session,
        "--auth",
        auth,
        "guard",
        "--foreground",
        "--interval",
        str(interval),
        "--max-hours",
        str(max_hours),
    ]
    if idle_timeout_explicit:
        cmd.extend(["--idle-timeout", str(idle_timeout)])
    return cmd


def start_guard_daemon(
    env_file: Path,
    session: str,
    auth: str,
    *,
    interval: int,
    idle_timeout: int,
    max_hours: float,
    idle_timeout_explicit: bool = False,
) -> int:
    existing = read_guard_pid()
    if existing is not None:
        print(f"[colab-remote] Guard daemon already running (pid={existing}).")
        return 0
    _ensure_logs_dir()
    cmd = build_guard_daemon_command(
        env_file,
        session,
        auth,
        interval=interval,
        idle_timeout=idle_timeout,
        max_hours=max_hours,
        idle_timeout_explicit=idle_timeout_explicit,
    )
    with GUARD_LOG.open("a", encoding="utf-8") as log_fh:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            cwd=str(ROOT_DIR),
        )
    GUARD_PID_FILE.write_text(str(proc.pid), encoding="utf-8")
    print(
        f"[colab-remote] Guard daemon started (pid={proc.pid}, interval={interval}s, "
        f"idle={idle_timeout}m, max={max_hours}h). Log: {GUARD_LOG}"
    )
    return 0


def print_guard_status(session: str) -> None:
    print("\n=== Guard & Session History ===")
    pid = read_guard_pid()
    print(f"Guard: {'running (pid=' + str(pid) + ')' if pid else 'not running'}")
    events = read_session_history(session)
    if not events:
        print("  (no local Colab CLI history for this session)")
        return
    for event in events[-3:]:
        print(f"  {format_history_event(event)}")
    terminations = [e for e in events if e.get("event_type") == "session_terminated"]
    if terminations:
        last = terminations[-1]
        reason = last.get("reason") or "unknown"
        meaning = {
            "pruned": "backend reclaim / assignment missing (not a user stop)",
            "user_requested": "explicit colab stop",
        }.get(reason, reason)
        print(f"Last termination: {last.get('timestamp', '?')} reason={reason} ({meaning})")


def resolve_guard_idle_timeout(
    env: dict[str, str],
    default_minutes: int,
    explicit_minutes: int | None = None,
) -> int:
    """Resolve the guard's live idle limit (CLI override > .env > startup default)."""
    if explicit_minutes is not None:
        return max(0, int(explicit_minutes))
    raw = env.get("COLAB_IDLE_TIMEOUT_MINUTES")
    if raw is None or not str(raw).strip():
        return max(0, int(default_minutes))
    try:
        return max(0, int(float(str(raw).strip())))
    except (TypeError, ValueError):
        return max(0, int(default_minutes))


def cmd_guard(args: argparse.Namespace) -> int:
    env_file = Path(args.env_file)
    eff = colab_config.resolve_config(
        cli_overrides={"session": args.session} if args.session else None,
        env_path=env_file,
        profiles_path=PROFILES_FILE,
    )
    env = colab_config.load_env_file(env_file)
    session = eff.session

    if args.stop:
        stop_guard_daemon()
        append_session_event({"event": "guard.stop_requested", "session": session})
        return 0
    if args.status:
        print_guard_status(session)
        return 0

    colab_bin = find_colab_bin()
    interval = int(args.interval if args.interval is not None else (env.get("COLAB_GUARD_INTERVAL_SECONDS", "600") or 600))
    idle_timeout = int(args.idle_timeout if args.idle_timeout is not None else eff.idle_timeout_minutes)
    max_hours = float(args.max_hours if args.max_hours is not None else (env.get("COLAB_GUARD_MAX_HOURS", "12") or 12))

    if args.daemon:
        return start_guard_daemon(
            env_file,
            session,
            args.auth,
            interval=interval,
            idle_timeout=idle_timeout,
            max_hours=max_hours,
            idle_timeout_explicit=args.idle_timeout is not None,
        )

    started_at = time.monotonic()
    if args.once:
        record = guard_cycle(
            session,
            args.auth,
            colab_bin=colab_bin,
            env=env,
            idle_timeout_minutes=idle_timeout,
            max_hours=max_hours,
            started_at=started_at,
            env_file=env_file,
        )
        print(json.dumps(record, indent=2))
        return 0 if record.get("action") != "session_gone" else 1

    # Foreground loop (also used by --daemon via --foreground).
    existing = read_guard_pid()
    if existing is not None and existing != os.getpid():
        print(f"[colab-remote] Guard already running (pid={existing}); refusing duplicate.")
        return 1
    _ensure_logs_dir()
    GUARD_PID_FILE.write_text(str(os.getpid()), encoding="utf-8")
    stop_requested = {"flag": False}

    def _handle_signal(_signum: int, _frame: Any) -> None:
        stop_requested["flag"] = True

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)
    append_session_event(
        {
            "event": "guard.started",
            "session": session,
            "interval_seconds": interval,
            "idle_timeout_minutes": idle_timeout,
            "max_hours": max_hours,
        }
    )
    append_guard_log(
        f"started session={session} interval={interval}s idle={idle_timeout}m max={max_hours}h"
    )
    exit_code = 0
    try:
        while not stop_requested["flag"]:
            # Re-read .env every cycle so reconnect/live config changes are picked up
            # without restarting the guard (new tunnel URL, and TUI idle-timeout edits).
            cycle_env = colab_config.load_env_file(env_file)
            cycle_idle = resolve_guard_idle_timeout(
                cycle_env,
                idle_timeout,
                explicit_minutes=args.idle_timeout,
            )
            if cycle_idle != idle_timeout:
                append_guard_log(f"idle timeout live-updated: {idle_timeout}m -> {cycle_idle}m")
                idle_timeout = cycle_idle
            record = guard_cycle(
                session,
                args.auth,
                colab_bin=colab_bin,
                env=cycle_env,
                idle_timeout_minutes=idle_timeout,
                max_hours=max_hours,
                started_at=started_at,
                env_file=env_file,
            )
            if record.get("action") in ("idle_stop", "max_hours_stop"):
                break
            if record.get("action") == "session_gone":
                exit_code = 1
                break
            for _ in range(max(1, interval)):
                if stop_requested["flag"]:
                    break
                time.sleep(1)
    finally:
        try:
            if GUARD_PID_FILE.exists() and GUARD_PID_FILE.read_text(encoding="utf-8").strip() == str(os.getpid()):
                GUARD_PID_FILE.unlink()
        except OSError:
            pass
        append_session_event({"event": "guard.stopped", "session": session, "exit_code": exit_code})
        append_guard_log(f"stopped (exit={exit_code})")
    return exit_code


def cmd_status(args: argparse.Namespace) -> int:
    colab_bin = find_colab_bin()
    eff = colab_config.resolve_config(
        cli_overrides={"session": args.session} if args.session else None,
        env_path=Path(args.env_file),
    )
    print("=== Colab Sessions ===")
    subprocess.run([colab_bin, f"--auth={args.auth}", "sessions"], check=False)
    print(f"\n=== Session '{eff.session}' Detail ===")
    subprocess.run([colab_bin, f"--auth={args.auth}", "status", "-s", eff.session], check=False)
    print("\n=== Worker & Endpoint Health ===")
    subprocess.run([str(ROOT_DIR / "scripts" / "worker.sh"), "health"], check=False)
    print("\n=== Local Loopback Bridge ===")
    b_url = local_bridge.bridge_base_url(Path(args.env_file))
    b_pid = local_bridge.read_bridge_pid()
    b_st = local_bridge.fetch_bridge_status(b_url)
    if b_st:
        print(f"Bridge: running at {b_url} (pid={b_pid or 'external'}, upstream={b_st.get('upstream_base_url') or 'unconfigured'})")
    else:
        print(f"Bridge: not running (start with `qwen4-worker bridge start`; url={b_url})")
    print_guard_status(eff.session)
    return 0


def cmd_logs(args: argparse.Namespace) -> int:
    colab_bin = find_colab_bin()
    eff = colab_config.resolve_config(
        cli_overrides={"session": args.session} if args.session else None,
        env_path=Path(args.env_file),
    )
    script = (
        "from pathlib import Path\n"
        "for name in ('proxy.log', 'backend.log', 'cloudflared.log'):\n"
        "    p = Path('/content/qwen4_runtime/logs') / name\n"
        "    print(f'=== {name} ===')\n"
        f"    print('\\n'.join(p.read_text(errors='ignore').splitlines()[-{args.lines}:]) if p.exists() else '(missing)')\n"
    )
    proc = subprocess.run(
        [colab_bin, f"--auth={args.auth}", "exec", "-s", eff.session, "--timeout", "30"],
        input=script,
        text=True,
    )
    return proc.returncode


def build_reconnect_script(proxy_port: int = 18080, cf_token: str = "", cf_static_url: str = "") -> str:
    """
    Self-contained Python snippet for `colab exec` that refreshes a dropped Cloudflare
    tunnel WITHOUT restarting the LLM backend or the auth proxy.

    1) Verifies the local auth proxy on 127.0.0.1:{proxy_port} is still listening.
    2) Kills any stale cloudflared and starts a fresh detached tunnel (named tunnel when
       cf_token + cf_static_url are provided, otherwise a quick tunnel with up to 4 retries).
    3) Prints QWEN4_RECONNECT_JSON={"base_url": "..."} for the host orchestrator.
    """
    return (
        "import json, re, socket, subprocess, sys, time\n"
        "from pathlib import Path\n"
        f"PROXY_PORT = {int(proxy_port)}\n"
        "CF_TOKEN = " + repr(cf_token) + "\n"
        "CF_STATIC_URL = " + repr(cf_static_url) + "\n"
        "BIN = Path('/content/qwen4_runtime/bin/cloudflared')\n"
        "LOG = Path('/content/qwen4_runtime/logs/cloudflared.log')\n"
        "s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)\n"
        "s.settimeout(3)\n"
        "try:\n"
        "    s.connect(('127.0.0.1', PROXY_PORT))\n"
        "except OSError:\n"
        "    print(f'ERROR: local proxy on 127.0.0.1:{PROXY_PORT} is not listening. "
        "Run `qwen4-worker up` first to (re)boot the full stack.', file=sys.stderr)\n"
        "    sys.exit(1)\n"
        "finally:\n"
        "    s.close()\n"
        "subprocess.run(['pkill', '-f', 'cloudflared'], stderr=subprocess.DEVNULL)\n"
        "time.sleep(2)\n"
        "LOG.parent.mkdir(parents=True, exist_ok=True)\n"
        "log_fh = LOG.open('w', encoding='utf-8')\n"
        "base_url = ''\n"
        "if CF_TOKEN and CF_STATIC_URL:\n"
        "    proc = subprocess.Popen(\n"
        "        [str(BIN), 'tunnel', '--no-autoupdate', 'run', '--token', CF_TOKEN],\n"
        "        stdin=subprocess.DEVNULL, stdout=log_fh, stderr=subprocess.STDOUT,\n"
        "        start_new_session=True,\n"
        "    )\n"
        "    time.sleep(4)\n"
        "    if proc.poll() is not None:\n"
        "        print('ERROR: named cloudflared tunnel exited early with code ' + str(proc.returncode), file=sys.stderr)\n"
        "        print(LOG.read_text(encoding='utf-8', errors='ignore')[-1500:], file=sys.stderr)\n"
        "        sys.exit(1)\n"
        "    base_url = CF_STATIC_URL.rstrip('/')\n"
        "else:\n"
        "    pat = re.compile(r'https://[a-z0-9-]+\\.trycloudflare\\.com')\n"
        "    for attempt in range(1, 5):\n"
        "        proc = subprocess.Popen(\n"
        "            [str(BIN), 'tunnel', '--no-autoupdate', '--url', f'http://127.0.0.1:{PROXY_PORT}'],\n"
        "            stdin=subprocess.DEVNULL, stdout=log_fh, stderr=subprocess.STDOUT,\n"
        "            start_new_session=True,\n"
        "        )\n"
        "        for _ in range(30):\n"
        "            if proc.poll() is not None:\n"
        "                break\n"
        "            m = pat.search(LOG.read_text(encoding='utf-8', errors='ignore'))\n"
        "            if m:\n"
        "                base_url = m.group(0)\n"
        "                break\n"
        "            time.sleep(1)\n"
        "        if base_url:\n"
        "            break\n"
        "        print(f'cloudflared quick-tunnel attempt {attempt}/4 failed; retrying ...', file=sys.stderr)\n"
        "        subprocess.run(['pkill', '-f', 'cloudflared'], stderr=subprocess.DEVNULL)\n"
        "        time.sleep(attempt * 4)\n"
        "    if not base_url:\n"
        "        print('ERROR: Cloudflare quick tunnel failed after 4 retries (trycloudflare.com rate-limit?). "
        "Set CLOUDFLARE_TUNNEL_TOKEN + CLOUDFLARE_TUNNEL_URL for a named tunnel.', file=sys.stderr)\n"
        "        sys.exit(1)\n"
        'print("QWEN4_RECONNECT_JSON=" + json.dumps({"base_url": base_url}))\n'
    )


def cmd_reconnect(args: argparse.Namespace) -> int:
    env_file = Path(args.env_file) if args.env_file else ENV_FILE
    env = colab_config.load_env_file(env_file)
    eff = colab_config.resolve_config(
        cli_overrides={"session": args.session} if args.session else None,
        env_path=env_file,
    )
    session = eff.session
    proxy_port = int(env.get("COLAB_PROXY_PORT", "18080") or 18080)
    cf_token = env.get("CLOUDFLARE_TUNNEL_TOKEN", "").strip()
    cf_static_url = env.get("CLOUDFLARE_TUNNEL_URL", "").strip()

    if args.dry_run:
        mode = "named" if (cf_token and cf_static_url) else "quick"
        print(f"[colab-remote][DRY-RUN] Would reconnect Cloudflare tunnel for session '{session}'")
        print(f"[colab-remote][DRY-RUN] Tunnel mode: {mode} | proxy_port={proxy_port}")
        print(f"[colab-remote][DRY-RUN] env_file={env_file}")
        return 0

    colab_bin = find_colab_bin()
    script = build_reconnect_script(proxy_port=proxy_port, cf_token=cf_token, cf_static_url=cf_static_url)
    print(f"[colab-remote] Reconnecting Cloudflare tunnel for session '{session}' (LLM backend untouched) ...")
    proc = subprocess.run(
        [colab_bin, f"--auth={args.auth}", "exec", "-s", session, "--timeout", "180"],
        input=script,
        text=True,
        capture_output=True,
    )
    sys.stdout.write(proc.stdout or "")
    sys.stderr.write(proc.stderr or "")
    if proc.returncode != 0:
        raise SystemExit(f"Remote tunnel reconnect failed with exit code {proc.returncode}")

    new_base_url = ""
    for line in (proc.stdout or "").splitlines():
        if line.strip().startswith("QWEN4_RECONNECT_JSON="):
            payload = json.loads(line.strip().split("=", 1)[1])
            new_base_url = str(payload.get("base_url", ""))
    if not new_base_url:
        raise SystemExit("Remote reconnect finished without emitting QWEN4_RECONNECT_JSON.")

    colab_config.upsert_env_vars(env_file, {"COLAB_API_BASE_URL": new_base_url}, source="reconnect")
    print(f"[colab-remote] Updated {env_file} with new endpoint: {new_base_url}")
    local_bridge.ensure_bridge_running(env_file)
    try:
        opencode_setup.sync_qwen_worker_route(env_file, target="colab")
    except Exception:
        pass
    print("[colab-remote] Restarting persistent Podman worker & verifying health ...")
    subprocess.run([str(ROOT_DIR / "scripts" / "worker.sh"), "restart"], check=True)
    health_ok, health_output = run_worker_health_with_retry()
    if not health_ok:
        print_health_failure_hint(session)
        if health_output.strip():
            print("\n--- last health output ---", file=sys.stderr)
            print(health_output[-3000:], file=sys.stderr)
        return 1
    print(health_output)
    print("[colab-remote] Tunnel reconnected. Run `qwen4-worker smoke-test` or dispatch tasks.")
    return 0


def cmd_down(args: argparse.Namespace) -> int:
    colab_bin = find_colab_bin()
    env_file = Path(args.env_file)
    eff = colab_config.resolve_config(
        cli_overrides={"session": args.session} if args.session else None,
        env_path=env_file,
    )
    stop_guard_daemon(quiet=True)
    print(f"[colab-remote] Releasing Colab session '{eff.session}' to stop compute billing ...")
    stop = stop_colab_session(colab_bin, args.auth, eff.session)
    if stop["ok"]:
        append_session_event({"event": "down.done", "session": eff.session, "stop_rc": stop["rc"]})
        print(f"[colab-remote] Colab session '{eff.session}' stopped; GPU released.")
        try:
            opencode_setup.sync_qwen_worker_route(env_file, target="openrouter")
        except Exception as exc:
            print(f"[colab-remote][WARN] Could not switch OpenCode qwen-worker to OpenRouter fallback: {exc}", file=sys.stderr)
        return 0
    if stop["not_found"]:
        append_session_event({"event": "down.absent", "session": eff.session})
        print(
            f"[colab-remote] No active Colab session '{eff.session}'; nothing to stop "
            "(GPU appears already released)."
        )
        try:
            opencode_setup.sync_qwen_worker_route(env_file, target="openrouter")
        except Exception:
            pass
        return 0
    append_session_event(
        {"event": "down.failed", "session": eff.session, "stop_rc": stop["rc"], "output": stop["output"][-500:]}
    )
    print(
        f"[colab-remote] Failed to stop Colab session '{eff.session}' (exit {stop['rc']}).",
        file=sys.stderr,
    )
    if stop["output"]:
        print(stop["output"], file=sys.stderr)
    return stop["rc"] or 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Automate & configure Google Colab Qwen 4 runtime")
    parser.add_argument("--session", "-s", default="", help="Colab CLI session name (overrides COLAB_SESSION)")
    parser.add_argument("--auth", choices=("oauth2", "adc"), default="oauth2", help="google-colab-cli auth mode")
    parser.add_argument("--env-file", default=str(ENV_FILE), help="Path to local .env file")
    sub = parser.add_subparsers(dest="command", required=True)

    p_up = sub.add_parser("up", help="Provision Colab GPU, boot Qwen 4 with optional CLI overrides, sync .env & restart worker")
    p_up.add_argument("--profile", choices=("free-t4-16gb", "pro-l4-24gb", "pro-a100-40gb", "ultra-a100-80gb"), default=None)
    p_up.add_argument("--gpu", choices=colab_config.ALLOWED_GPUS, default=None, help="Override Colab GPU accelerator")
    p_up.add_argument("--high-mem", dest="high_mem", action="store_true", default=None, help="Request high-RAM Colab VM")
    p_up.add_argument("--no-high-mem", dest="high_mem", action="store_false", help="Disable high-RAM VM flag")
    p_up.add_argument("--quant", choices=tuple(colab_config.QUANT_CATALOG.keys()), default=None, help="Override Unsloth GGUF quantization")
    p_up.add_argument("--ctx-size", "--ctx", dest="ctx_size", type=int, default=None, help="Override context window (e.g. 32768, 65536, 98304, 131072)")
    p_up.add_argument("--parallel", type=int, default=None, help="Override llama-server parallel slot count (1-8)")
    p_up.add_argument("--batch-size", type=int, default=None, help="Override logical batch size")
    p_up.add_argument("--ubatch-size", type=int, default=None, help="Override physical ubatch size")
    p_up.add_argument("--lazy-mode", choices=colab_config.ALLOWED_LAZY_MODES, default=None, help="Engram mmap lazy mode (on=disk, off=RAM)")
    p_up.add_argument("--cache-kv", choices=colab_config.ALLOWED_KV_TYPES, default=None, help="KV cache quantization (q8_0, q4_0, f16)")
    p_up.add_argument("--mtp", dest="enable_mtp", action="store_true", default=None, help="Enable speculative decoding")
    p_up.add_argument("--no-mtp", dest="enable_mtp", action="store_false", help="Disable speculative decoding")
    p_up.add_argument("--spec-mode", dest="spec_mode", choices=colab_config.ALLOWED_SPEC_MODES, default=None, help="Speculative drafter mode: dflash2 (block-diffusion, fastest), mtp (built-in), or off")
    p_up.add_argument("--dflash2", dest="spec_mode", action="store_const", const="dflash2", help="Shortcut for --spec-mode dflash2")
    p_up.add_argument("--dflash-file", dest="dflash_file", default=None, help="Override DFlash2 GGUF path in HF repo (default: MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf)")
    p_up.add_argument("--mtp-draft-max", type=int, default=None, help="Speculative draft tokens per step (1-16; recommended: 7 for dflash2, 3 for mtp)")
    p_up.add_argument("--n-cpu-moe", dest="n_cpu_moe", type=int, default=None, help="Offload MoE experts of first N layers to CPU RAM (0=all GPU, 40=all CPU; pair with --moe-cache-mib for T4/L4)")
    p_up.add_argument("--moe-cache-mib", dest="moe_cache_mib", type=int, default=None, help="GPU LRU cache size in MiB for CPU-offloaded MoE experts (e.g. 9216 on 16GB T4, 12288 on 24GB L4)")
    p_up.add_argument("--moe-cache-cpu-share", dest="moe_cache_cpu_share", type=float, default=None, help="Fraction (0.0-1.0) of MoE cache misses computed on CPU")
    p_up.add_argument("--reasoning", choices=colab_config.ALLOWED_REASONING_EFFORTS, default=None, help="Qwen 4 reasoning effort (low, high, xhigh, off, auto)")
    p_up.add_argument("--temp", type=float, default=None, help="Sampling temperature (0.0-2.0)")
    p_up.add_argument("--top-p", type=float, default=None, help="Sampling top_p (0.0-1.0]")
    p_up.add_argument("--top-k", type=int, default=None, help="Sampling top_k")
    p_up.add_argument("--presence-penalty", type=float, default=None, help="Sampling presence penalty (-2.0 to 2.0)")
    p_up.add_argument("--use-vllm", dest="use_vllm", action="store_true", default=None, help="Use vLLM FP8 backend (A100 80GB / H100)")
    p_up.add_argument("--no-vllm", dest="use_vllm", action="store_false", help="Use llama-server GGUF backend")
    p_up.add_argument("--vision", dest="vision", action="store_true", default=None, help="Enable Qwen 4 multimodal vision projector (mmproj)")
    p_up.add_argument("--no-vision", dest="vision", action="store_false", help="Disable multimodal vision projector (text-only)")
    p_up.add_argument("--mmproj-file", dest="mmproj_file", default=None, help="Vision projector GGUF filename (default: mmproj-F16.gguf)")
    p_up.add_argument("--mmproj-offload", dest="mmproj_offload", action="store_true", default=None, help="Offload vision projector to GPU (+~1.2 GiB VRAM)")
    p_up.add_argument("--no-mmproj-offload", dest="mmproj_offload", action="store_false", help="Run vision projector on CPU (0 VRAM overhead; recommended for L4/T4)")
    p_up.add_argument("--idle-timeout", dest="idle_timeout", type=int, default=None, help="Auto-stop proxy after N idle minutes (0 = disabled)")
    p_up.add_argument("--save", action="store_true", help="Also persist CLI overrides into .env")
    p_up.add_argument("--dry-run", action="store_true", help="Print resolved config + VRAM estimate without starting Colab")
    p_up.add_argument("--recreate", action="store_true", help="Stop and recreate the Colab session from scratch")
    p_up.add_argument("--provision-retries", type=int, default=None, help="Max attempts on transient Colab 503 GPU capacity errors (default: COLAB_PROVISION_RETRIES or 5)")
    p_up.add_argument("--provision-wait", type=float, default=None, help="Initial backoff seconds between capacity retries, capped at 60s (default: COLAB_PROVISION_WAIT_SECONDS or 20)")
    p_up.add_argument("--guard", action="store_true", help="Start the host-side guard daemon after a successful boot (keepalive + real idle stop)")

    p_cfg = sub.add_parser("config", help="Show, set, or reset Colab config overrides in .env")
    cfg_sub = p_cfg.add_subparsers(dest="config_action", required=True)
    cfg_sub.add_parser("show", help="Show effective config table with sources and VRAM estimate")
    p_set = cfg_sub.add_parser("set", help="Persist key=value overrides into .env (e.g. reasoning=high ctx=98304)")
    p_set.add_argument("pairs", nargs="+", help="Assignments like profile=pro-l4-24gb ctx=98304 reasoning=low mtp=1")
    p_reset = cfg_sub.add_parser("reset", help="Reset Colab overrides in .env back to profile defaults")
    p_reset.add_argument("--profile", choices=("free-t4-16gb", "pro-l4-24gb", "pro-a100-40gb", "ultra-a100-80gb"), default="")
    cfg_sub.add_parser("apply", help="Push live-updatable settings (idle timeout, reasoning) to running Colab without restart")

    p_status = sub.add_parser("status", help="Show active Colab sessions and worker health")
    p_status.add_argument("--session", "-s", default=argparse.SUPPRESS, help="Override Colab CLI session name")
    p_status.add_argument("--env-file", default=argparse.SUPPRESS, help="Path to local .env file")
    p_status.add_argument("--auth", choices=("oauth2", "adc"), default=argparse.SUPPRESS, help="google-colab-cli auth mode")
    p_logs = sub.add_parser("logs", help="Tail remote Colab inference/proxy/tunnel logs")
    p_logs.add_argument("-n", "--lines", type=int, default=40)
    p_reconnect = sub.add_parser(
        "reconnect",
        help="Refresh a dropped Cloudflare tunnel without restarting the LLM backend",
    )
    p_reconnect.add_argument("--session", "-s", default=argparse.SUPPRESS, help="Override Colab CLI session name")
    p_reconnect.add_argument("--env-file", default=argparse.SUPPRESS, help="Path to local .env file")
    p_reconnect.add_argument("--auth", choices=("oauth2", "adc"), default=argparse.SUPPRESS, help="google-colab-cli auth mode")
    p_reconnect.add_argument("--dry-run", action="store_true", help="Print session & tunnel target without calling colab")

    p_guard = sub.add_parser(
        "guard",
        help="Host-side keepalive: periodic Colab kernel heartbeat + real idle GPU stop",
    )
    p_guard.add_argument("--session", "-s", default=argparse.SUPPRESS, help="Override Colab CLI session name")
    p_guard.add_argument("--env-file", default=argparse.SUPPRESS, help="Path to local .env file")
    p_guard.add_argument("--auth", choices=("oauth2", "adc"), default=argparse.SUPPRESS, help="google-colab-cli auth mode")
    p_guard.add_argument("--foreground", action="store_true", help=argparse.SUPPRESS)
    p_guard.add_argument("--daemon", action="store_true", help="Start the guard in the background (PID file + logs/)")
    p_guard.add_argument("--stop", action="store_true", help="Stop a running guard daemon")
    p_guard.add_argument("--status", action="store_true", help="Show guard status and recent session lifecycle events")
    p_guard.add_argument("--once", action="store_true", help="Run one guard cycle and exit")
    p_guard.add_argument("--interval", type=int, default=None, help="Seconds between guard cycles (default: COLAB_GUARD_INTERVAL_SECONDS or 600)")
    p_guard.add_argument("--idle-timeout", type=int, default=None, help="Stop the GPU after N idle minutes, 0=disabled (default: COLAB_IDLE_TIMEOUT_MINUTES)")
    p_guard.add_argument("--max-hours", type=float, default=None, help="Safety cap: stop the GPU after N hours (default: COLAB_GUARD_MAX_HOURS or 12)")

    sub.add_parser("down", help="Stop and release the remote Colab GPU VM")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.command == "up":
        return cmd_up(args)
    if args.command == "config":
        return cmd_config(args)
    if args.command == "status":
        return cmd_status(args)
    if args.command == "logs":
        return cmd_logs(args)
    if args.command == "reconnect":
        return cmd_reconnect(args)
    if args.command == "guard":
        return cmd_guard(args)
    if args.command == "down":
        return cmd_down(args)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
