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
  - `status` : Show active Colab sessions & local worker health
  - `logs`   : Tail remote Colab backend/proxy/cloudflared logs
  - `down`   : Stop & release the billable Colab GPU VM cleanly
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
ENV_FILE = ROOT_DIR / ".env"
PROFILES_FILE = ROOT_DIR / "config" / "profiles.yaml"
PROXY_FILE = ROOT_DIR / "colab" / "auth_compat_proxy.py"
BOOTSTRAP_FILE = ROOT_DIR / "colab" / "remote_bootstrap.py"

sys.path.insert(0, str(SCRIPT_DIR))
import colab_config  # noqa: E402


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
            ("enable_mtp", f"{eff.enable_mtp} (draft_n_max={eff.mtp_draft_max})"),
            ("reasoning_effort", eff.reasoning_effort),
            ("sampling", f"temp={eff.temp}, top_p={eff.top_p}, top_k={eff.top_k}, presence_penalty={eff.presence_penalty}"),
            ("idle_timeout", f"{eff.idle_timeout_minutes} min (auto-stop)" if eff.idle_timeout_minutes > 0 else "disabled (0)"),
            ("session", eff.session),
        ]
        source_keys = [
            "profile", "gpu", "use_vllm", "quant", "ctx_size", "parallel", "batch_size",
            "lazy_mode", "cache_kv", "enable_mtp", "reasoning_effort", "temp", "idle_timeout_minutes", "session",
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
        ("mtp_draft_max", "mtp_draft_max"),
        ("reasoning", "reasoning_effort"),
        ("temp", "temp"),
        ("top_p", "top_p"),
        ("top_k", "top_k"),
        ("presence_penalty", "presence_penalty"),
        ("use_vllm", "use_vllm"),
        ("session", "session"),
        ("idle_timeout", "idle_timeout_minutes"),
    ]
    for attr, key in mapping:
        val = getattr(args, attr, None)
        if val is not None and val != "":
            ov[key] = val
    return ov


def cmd_up(args: argparse.Namespace) -> int:
    env_file = Path(args.env_file)
    cli_overrides = extract_cli_overrides(args)
    eff = colab_config.resolve_config(cli_overrides=cli_overrides, env_path=env_file, profiles_path=PROFILES_FILE)

    print_config_table(eff)

    if args.save:
        colab_config.upsert_env_vars(env_file, eff.to_env_overrides())
        print(f"[colab-remote] Saved effective overrides to {env_file}")

    if args.dry_run:
        print("[colab-remote][DRY-RUN] Config validated. No Colab GPU allocated.")
        return 0

    colab_bin = find_colab_bin()
    env = colab_config.load_env_file(env_file)
    api_key = env.get("COLAB_API_KEY", "").strip()
    if not api_key or "replace-with" in api_key or len(api_key) < 16:
        api_key = "qwen4_" + secrets.token_urlsafe(36)
        colab_config.upsert_env_vars(env_file, {"COLAB_API_KEY": api_key})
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
        "COLAB_MTP_DRAFT_MAX": str(eff.mtp_draft_max),
        "COLAB_REASONING_EFFORT": eff.reasoning_effort,
        "COLAB_TEMP": str(eff.temp),
        "COLAB_TOP_P": str(eff.top_p),
        "COLAB_TOP_K": str(eff.top_k),
        "COLAB_PRESENCE_PENALTY": str(eff.presence_penalty),
    }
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
    )
    print(f"\n[colab-remote] Updated {env_file} with live endpoint: {ready_payload['base_url']}")
    print("[colab-remote] Restarting persistent Podman worker & verifying health ...")
    subprocess.run([str(ROOT_DIR / "scripts" / "worker.sh"), "restart"], check=True)
    subprocess.run([str(ROOT_DIR / "scripts" / "worker.sh"), "health"], check=True)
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
        colab_config.reset_env_overrides(env_file, profile=args.profile or None)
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
            "mtp_draft_max": "COLAB_MTP_DRAFT_MAX",
            "reasoning": "COLAB_REASONING_EFFORT",
            "reasoning_effort": "COLAB_REASONING_EFFORT",
            "temp": "COLAB_TEMP",
            "top_p": "COLAB_TOP_P",
            "top_k": "COLAB_TOP_K",
            "presence_penalty": "COLAB_PRESENCE_PENALTY",
            "use_vllm": "COLAB_USE_VLLM",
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
            for stale_k in ("COLAB_GPU", "COLAB_HIGH_MEM", "COLAB_QUANT", "COLAB_CTX_SIZE", "COLAB_PARALLEL", "COLAB_BATCH_SIZE", "COLAB_UBATCH_SIZE", "COLAB_LAZY_MODE", "COLAB_CACHE_KV", "COLAB_USE_VLLM"):
                merged_env.pop(stale_k, None)
            colab_config.reset_env_overrides(env_file, profile=updates["COLAB_PROFILE"])
        merged_env.update(updates)
        eff = colab_config.resolve_config(env_dict=merged_env, profiles_path=PROFILES_FILE)
        colab_config.upsert_env_vars(env_file, updates)
        print(f"[colab-config] Updated {env_file}: {', '.join(f'{k}={v}' for k, v in updates.items())}")
        if {"COLAB_IDLE_TIMEOUT_MINUTES", "COLAB_REASONING_EFFORT"} & set(updates.keys()):
            live_res = colab_config.apply_live_config(env_file, eff)
            if live_res["ok"]:
                print("[colab-config] Also applied LIVE to running Colab proxy (zero downtime).")
        print_config_table(eff)
        return 0

    return 2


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

    colab_config.upsert_env_vars(env_file, {"COLAB_API_BASE_URL": new_base_url})
    print(f"[colab-remote] Updated {env_file} with new endpoint: {new_base_url}")
    print("[colab-remote] Restarting persistent Podman worker & verifying health ...")
    subprocess.run([str(ROOT_DIR / "scripts" / "worker.sh"), "restart"], check=True)
    subprocess.run([str(ROOT_DIR / "scripts" / "worker.sh"), "health"], check=True)
    print("[colab-remote] Tunnel reconnected. Run `qwen4-worker smoke-test` or dispatch tasks.")
    return 0


def cmd_down(args: argparse.Namespace) -> int:
    colab_bin = find_colab_bin()
    eff = colab_config.resolve_config(
        cli_overrides={"session": args.session} if args.session else None,
        env_path=Path(args.env_file),
    )
    print(f"[colab-remote] Stopping Colab session '{eff.session}' to stop compute billing ...")
    proc = subprocess.run([colab_bin, f"--auth={args.auth}", "stop", "-s", eff.session])
    return proc.returncode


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
    p_up.add_argument("--mtp", dest="enable_mtp", action="store_true", default=None, help="Enable built-in MTP speculative decoding")
    p_up.add_argument("--no-mtp", dest="enable_mtp", action="store_false", help="Disable built-in MTP speculative decoding")
    p_up.add_argument("--mtp-draft-max", type=int, default=None, help="MTP draft tokens per step (1-8, recommended: 3)")
    p_up.add_argument("--reasoning", choices=colab_config.ALLOWED_REASONING_EFFORTS, default=None, help="Qwen 4 reasoning effort (low, high, xhigh, off, auto)")
    p_up.add_argument("--temp", type=float, default=None, help="Sampling temperature (0.0-2.0)")
    p_up.add_argument("--top-p", type=float, default=None, help="Sampling top_p (0.0-1.0]")
    p_up.add_argument("--top-k", type=int, default=None, help="Sampling top_k")
    p_up.add_argument("--presence-penalty", type=float, default=None, help="Sampling presence penalty (-2.0 to 2.0)")
    p_up.add_argument("--use-vllm", dest="use_vllm", action="store_true", default=None, help="Use vLLM FP8 backend (A100 80GB / H100)")
    p_up.add_argument("--no-vllm", dest="use_vllm", action="store_false", help="Use llama-server GGUF backend")
    p_up.add_argument("--idle-timeout", dest="idle_timeout", type=int, default=None, help="Auto-stop proxy after N idle minutes (0 = disabled)")
    p_up.add_argument("--save", action="store_true", help="Also persist CLI overrides into .env")
    p_up.add_argument("--dry-run", action="store_true", help="Print resolved config + VRAM estimate without starting Colab")
    p_up.add_argument("--recreate", action="store_true", help="Stop and recreate the Colab session from scratch")
    p_up.add_argument("--provision-retries", type=int, default=None, help="Max attempts on transient Colab 503 GPU capacity errors (default: COLAB_PROVISION_RETRIES or 5)")
    p_up.add_argument("--provision-wait", type=float, default=None, help="Initial backoff seconds between capacity retries, capped at 60s (default: COLAB_PROVISION_WAIT_SECONDS or 20)")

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
    if args.command == "down":
        return cmd_down(args)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
