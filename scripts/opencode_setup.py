#!/usr/bin/env python3
"""
OpenCode Harness Configurator for Colab Qwen 4 (`qwen4-worker opencode`).

Wires the local OpenCode CLI/TUI directly to the fixed local loopback bridge
(default: http://127.0.0.1:4141) so Qwen 4 works natively with:
  - Host skills, subagents, LSP, native image `read`, and MCP servers (e.g. Playwright MCP)
  - Zero Podman container overhead for everyday coding & visual UI inspection
  - Zero config breakage when Cloudflare Quick Tunnel URLs rotate (bridge hot-reloads `.env`)
  - Choice of OpenAI-compatible (`/v1`, recommended for llama.cpp vision & tools) or
    Anthropic-compatible (`/`) protocol — or `both` for side-by-side comparison.

Always merges non-destructively into existing `opencode.json` files without clobbering
other providers, agents, instructions, or MCP servers.
"""

from __future__ import annotations

import argparse
import copy
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
DEFAULT_ENV_FILE = ROOT_DIR / ".env"
GLOBAL_OPENCODE_CONFIG = Path.home() / ".config" / "opencode" / "opencode.json"

sys.path.insert(0, str(SCRIPT_DIR))
import colab_config  # noqa: E402
import local_bridge  # noqa: E402

ALLOWED_PROTOCOLS = ("openai", "anthropic", "both")


def build_provider_block(
    *,
    protocol: str,
    bridge_url: str,
    served_model: str,
    ctx_size: int = 131072,
    max_output_tokens: int = 16384,
    provider_label: str = "Qwen 4 (Colab)",
) -> dict[str, Any]:
    """Build an OpenCode v2 provider config entry targeting the fixed local bridge."""
    clean_url = bridge_url.rstrip("/")
    if protocol == "anthropic":
        pkg = "@opencode/ai/providers/anthropic-compatible"
        base_url = clean_url
    elif protocol == "openai":
        pkg = "@opencode/ai/providers/openai-compatible"
        base_url = f"{clean_url}/v1"
    else:
        raise ValueError(f"Unsupported protocol {protocol!r}; expected 'openai' or 'anthropic'.")

    return {
        "name": provider_label,
        "package": pkg,
        "settings": {
            "baseURL": base_url,
            "apiKey": "local-bridge",
        },
        "models": {
            served_model: {
                "modelID": served_model,
                "name": f"Qwen4 ({served_model})",
                "capabilities": {
                    "tools": True,
                    "input": ["text", "image"],
                    "output": ["text"],
                },
                "limit": {
                    "context": int(ctx_size),
                    "output": int(max_output_tokens),
                },
            }
        },
    }


def _build_playwright_mcp_command() -> list[str]:
    """Build a reliable headless Playwright MCP launch command for the current host."""
    cmd = ["npx", "-y", "@playwright/mcp@latest", "--headless"]
    chrome_bin = shutil.which("google-chrome") or shutil.which("google-chrome-stable")
    if not chrome_bin:
        chromium_bin = shutil.which("chromium") or shutil.which("chromium-browser")
        if chromium_bin:
            cmd.extend(["--executable-path", chromium_bin])
    return cmd


def build_opencode_overlay(
    *,
    bridge_url: str,
    served_model: str = "qwen4-35b-a3b",
    protocol: str = "openai",
    ctx_size: int = 131072,
    max_output_tokens: int = 16384,
    include_playwright: bool = False,
    include_agent: bool = True,
    read_only_agent: bool = False,
    agent_model: str | None = None,
) -> dict[str, Any]:
    """Build the minimal OpenCode config overlay to merge into global or project config."""
    if protocol not in ALLOWED_PROTOCOLS:
        raise ValueError(f"Invalid protocol {protocol!r}. Choose from: {', '.join(ALLOWED_PROTOCOLS)}")

    providers: dict[str, Any] = {}
    if protocol in ("openai", "both"):
        providers["qwen4"] = build_provider_block(
            protocol="openai",
            bridge_url=bridge_url,
            served_model=served_model,
            ctx_size=ctx_size,
            max_output_tokens=max_output_tokens,
            provider_label="Qwen 4 (Colab · OpenAI)",
        )
    if protocol == "anthropic":
        providers["qwen4"] = build_provider_block(
            protocol="anthropic",
            bridge_url=bridge_url,
            served_model=served_model,
            ctx_size=ctx_size,
            max_output_tokens=max_output_tokens,
            provider_label="Qwen 4 (Colab · Anthropic)",
        )
    elif protocol == "both":
        providers["qwen4-anthropic"] = build_provider_block(
            protocol="anthropic",
            bridge_url=bridge_url,
            served_model=served_model,
            ctx_size=ctx_size,
            max_output_tokens=max_output_tokens,
            provider_label="Qwen 4 (Colab · Anthropic)",
        )

    overlay: dict[str, Any] = {
        "$schema": "https://opencode.ai/config.json",
        "providers": providers,
    }

    if include_agent:
        eff_agent_model = agent_model or f"qwen4/{served_model}"
        agent_entry: dict[str, Any] = {
            "description": (
                "Qwen 4 Colab read-only analysis subagent"
                if read_only_agent
                else "Qwen 4 implementation subagent (Colab GPU when online; OpenRouter 1M fallback when offline)"
            ),
            "mode": "subagent",
            "model": eff_agent_model,
        }
        if read_only_agent:
            agent_entry["permission"] = {
                "edit": "deny",
                "bash": "deny",
                "webfetch": "deny",
            }
        overlay["agents"] = {"qwen-worker": agent_entry}

    if include_playwright:
        overlay["mcp"] = {
            "servers": {
                "playwright": {
                    "type": "local",
                    "command": _build_playwright_mcp_command(),
                    "codemode": False,
                }
            }
        }

    return overlay


def merge_opencode_config(existing: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    """Deep-merge overlay into existing OpenCode config without clobbering unrelated keys."""
    merged = copy.deepcopy(existing) if isinstance(existing, dict) else {}
    merged.setdefault("$schema", overlay.get("$schema", "https://opencode.ai/config.json"))

    if "providers" in overlay:
        providers = merged.get("providers")
        if not isinstance(providers, dict):
            providers = {}
        for k, v in overlay["providers"].items():
            providers[k] = copy.deepcopy(v)
        merged["providers"] = providers

    if "agents" in overlay:
        agents = merged.get("agents")
        if not isinstance(agents, dict):
            agents = {}
        for k, v in overlay["agents"].items():
            agents[k] = copy.deepcopy(v)
        merged["agents"] = agents

    if "mcp" in overlay:
        mcp = merged.get("mcp")
        if not isinstance(mcp, dict):
            mcp = {}
        servers = mcp.get("servers")
        if not isinstance(servers, dict):
            servers = {}
        for k, v in (overlay["mcp"].get("servers") or {}).items():
            servers[k] = copy.deepcopy(v)
        mcp["servers"] = servers
        merged["mcp"] = mcp

    return merged


def remove_qwen4_from_config(existing: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Remove only qwen4 / qwen4-anthropic providers and qwen-worker agent from an OpenCode config."""
    updated = copy.deepcopy(existing) if isinstance(existing, dict) else {}
    removed: list[str] = []

    providers = updated.get("providers")
    if isinstance(providers, dict):
        for key in ("qwen4", "qwen4-anthropic"):
            if key in providers:
                del providers[key]
                removed.append(f"providers.{key}")
        if not providers:
            updated.pop("providers", None)

    agents = updated.get("agents")
    if isinstance(agents, dict) and "qwen-worker" in agents:
        del agents["qwen-worker"]
        removed.append("agents.qwen-worker")
        if not agents:
            updated.pop("agents", None)

    return updated, removed


def load_json_config(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        return {}
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return data


def _resolve_target_path(args: argparse.Namespace) -> Path:
    if getattr(args, "config_path", None):
        return Path(args.config_path).expanduser().resolve()
    if getattr(args, "global_scope", False):
        return GLOBAL_OPENCODE_CONFIG
    project_dir = Path(getattr(args, "project", None) or ".").expanduser().resolve()
    return project_dir / "opencode.json"


def _reload_opencode_best_effort() -> bool:
    if shutil.which("opencode") is None:
        return False
    try:
        proc = subprocess.run(["opencode", "reload"], text=True, capture_output=True, timeout=5)
        return proc.returncode == 0
    except Exception:
        return False


def sync_qwen_worker_route(
    env_file: Path = DEFAULT_ENV_FILE,
    *,
    target: str = "auto",
    config_path: Path = GLOBAL_OPENCODE_CONFIG,
    quiet: bool = False,
    dry_run: bool = False,
    probe_fn: Any = None,
) -> dict[str, Any]:
    """
    Synchronize `agents.qwen-worker.model` in OpenCode config between Colab and OpenRouter.

      - target='colab'      -> `qwen4/<served_model>` (and syncs active profile context size)
      - target='openrouter' -> `openrouter/qwen/qwen4-35b-a3b#high` (OpenCode's native OpenRouter account, 1M ctx)
      - target='auto'       -> probes Colab `/health`; chooses 'colab' if alive, else 'openrouter' (if enabled)

    Never creates an opencode.json if none exists, and never modifies configs without `qwen-worker`.
    """
    if target not in ("auto", "colab", "openrouter"):
        raise ValueError(f"Invalid sync target {target!r}. Expected 'auto', 'colab', or 'openrouter'.")
    if not config_path.exists():
        return {"ok": True, "changed": False, "route": "", "reason": f"config absent: {config_path}"}

    try:
        existing = load_json_config(config_path)
    except Exception as exc:
        return {"ok": False, "changed": False, "route": "", "reason": f"invalid JSON: {exc}"}

    agents = existing.get("agents")
    if not isinstance(agents, dict) or "qwen-worker" not in agents:
        return {"ok": True, "changed": False, "route": "", "reason": "no qwen-worker agent configured"}

    env = colab_config.load_env_file(env_file)
    eff, _ = colab_config.resolve_config_safe(env_path=env_file)
    served_model = (env.get("COLAB_SERVED_MODEL") or "qwen4-35b-a3b").strip()
    fb = local_bridge.resolve_openrouter_fallback_spec(env)
    probe = probe_fn if probe_fn is not None else local_bridge.check_colab_alive

    reason = target
    if target == "auto":
        alive, probe_reason = probe(env_file)
        if alive:
            chosen_route = "colab"
            reason = "colab_healthy"
        elif fb["enabled"]:
            chosen_route = "openrouter"
            reason = f"colab_offline:{probe_reason}"
        else:
            chosen_route = "colab"
            reason = f"colab_offline_fallback_disabled:{probe_reason}"
    elif target == "openrouter":
        if not fb["enabled"]:
            if not quiet:
                print("[opencode] OpenRouter fallback is disabled (OPENROUTER_FALLBACK=0); leaving qwen-worker unchanged.")
            return {"ok": True, "changed": False, "route": "colab", "reason": "fallback_disabled"}
        chosen_route = "openrouter"
    else:
        chosen_route = "colab"

    new_model = f"qwen4/{served_model}" if chosen_route == "colab" else str(fb["opencode_model"])
    updated = copy.deepcopy(existing)
    old_model = updated["agents"]["qwen-worker"].get("model")
    changed = old_model != new_model
    updated["agents"]["qwen-worker"]["model"] = new_model

    # Keep Colab provider context limit synced with active profile (e.g. 131K vs 262K)
    providers = updated.get("providers")
    if isinstance(providers, dict):
        for pkey in ("qwen4", "qwen4-anthropic"):
            pobj = providers.get(pkey)
            if isinstance(pobj, dict):
                mobj = (pobj.get("models") or {}).get(served_model)
                if isinstance(mobj, dict):
                    lim = mobj.get("limit")
                    if isinstance(lim, dict) and lim.get("context") != int(eff.ctx_size):
                        lim["context"] = int(eff.ctx_size)
                        changed = True

    if dry_run:
        if not quiet:
            print(f"[opencode][DRY-RUN] {config_path}: qwen-worker model {old_model!r} -> {new_model!r} (route={chosen_route}, reason={reason})")
        return {"ok": True, "changed": changed, "route": chosen_route, "model": new_model, "old_model": old_model, "reason": reason}

    if changed:
        config_path.write_text(json.dumps(updated, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        reloaded = _reload_opencode_best_effort()
        if not quiet:
            reload_note = " (reloaded OpenCode)" if reloaded else ""
            print(f"[opencode] Synced qwen-worker -> {new_model} (route={chosen_route}, reason={reason}){reload_note}")
    elif not quiet:
        print(f"[opencode] qwen-worker already routed to {new_model} (route={chosen_route}).")

    return {"ok": True, "changed": changed, "route": chosen_route, "model": new_model, "old_model": old_model, "reason": reason}


def main() -> int:
    parser = argparse.ArgumentParser(description="Configure OpenCode CLI/TUI as a host harness for Colab Qwen 4")
    parser.add_argument("--env-file", type=Path, default=DEFAULT_ENV_FILE, help="Path to orchestrator .env")
    sub = parser.add_subparsers(dest="action", required=True)

    p_init = sub.add_parser("init", help="Merge qwen4 provider + qwen-worker subagent into opencode.json")
    scope = p_init.add_mutually_exclusive_group()
    scope.add_argument("--global", dest="global_scope", action="store_true", help="Write to ~/.config/opencode/opencode.json (available in all projects)")
    scope.add_argument("--project", default=None, help="Write to <DIR>/opencode.json (default: current directory)")
    scope.add_argument("--config-path", default=None, help="Explicit opencode.json file path")
    p_init.add_argument("--protocol", choices=ALLOWED_PROTOCOLS, default="openai", help="API protocol: openai (default, best for llama.cpp vision & tools), anthropic, or both")
    p_init.add_argument("--playwright", action="store_true", help="Also configure @playwright/mcp@latest (codemode=false) for visual UI inspection")
    p_init.add_argument("--read-only-agent", action="store_true", help="Configure qwen-worker subagent with read-only permissions")
    p_init.add_argument("--target", choices=("auto", "colab", "openrouter"), default="auto", help="Initial qwen-worker route: auto (Colab if alive else OpenRouter 1M fallback), colab, or openrouter")
    p_init.add_argument("--no-bridge-start", action="store_true", help="Skip auto-starting the local loopback bridge")
    p_init.add_argument("--dry-run", action="store_true", help="Print merged config JSON without writing to disk")

    p_sync = sub.add_parser("sync", help="Sync qwen-worker subagent route between Colab GPU and OpenRouter 1M fallback")
    s_scope = p_sync.add_mutually_exclusive_group()
    s_scope.add_argument("--global", dest="global_scope", action="store_true", help="Sync ~/.config/opencode/opencode.json (default)")
    s_scope.add_argument("--project", default=None, help="Sync <DIR>/opencode.json")
    s_scope.add_argument("--config-path", default=None, help="Explicit opencode.json file path")
    p_sync.add_argument("--target", choices=("auto", "colab", "openrouter"), default="auto", help="Target route (default: auto probes live Colab /health)")
    p_sync.add_argument("--dry-run", action="store_true", help="Print planned route switch without writing")

    p_status = sub.add_parser("status", help="Inspect OpenCode harness, local bridge, and Colab/OpenRouter failover wiring")
    p_status.add_argument("--project", default=".", help="Project directory to inspect (default: .)")

    p_remove = sub.add_parser("remove", help="Remove qwen4 provider and qwen-worker agent from opencode.json")
    r_scope = p_remove.add_mutually_exclusive_group()
    r_scope.add_argument("--global", dest="global_scope", action="store_true")
    r_scope.add_argument("--project", default=None)
    r_scope.add_argument("--config-path", default=None)

    args = parser.parse_args()
    env_file = Path(args.env_file)
    env = colab_config.load_env_file(env_file)
    eff, _ = colab_config.resolve_config_safe(env_path=env_file)
    served_model = (env.get("COLAB_SERVED_MODEL") or "qwen4-35b-a3b").strip()
    max_out = int(env.get("WORKER_MAX_OUTPUT_TOKENS") or 16384)
    b_url = local_bridge.bridge_base_url(env_file)

    if args.action == "init":
        target_path = _resolve_target_path(args)
        existing = load_json_config(target_path)
        fb = local_bridge.resolve_openrouter_fallback_spec(env)
        if args.target == "openrouter" and fb["enabled"]:
            initial_agent_model = str(fb["opencode_model"])
        elif args.target == "auto" and fb["enabled"]:
            alive, _ = local_bridge.check_colab_alive(env_file, timeout=2.5)
            initial_agent_model = f"qwen4/{served_model}" if alive else str(fb["opencode_model"])
        else:
            initial_agent_model = f"qwen4/{served_model}"
        overlay = build_opencode_overlay(
            bridge_url=b_url,
            served_model=served_model,
            protocol=args.protocol,
            ctx_size=eff.ctx_size,
            max_output_tokens=max_out,
            include_playwright=args.playwright,
            read_only_agent=args.read_only_agent,
            agent_model=initial_agent_model,
        )
        merged = merge_opencode_config(existing, overlay)
        if args.dry_run:
            print(f"[opencode][DRY-RUN] Target: {target_path}")
            print(json.dumps(merged, indent=2, ensure_ascii=False))
            return 0

        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_path.write_text(json.dumps(merged, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(
            f"[opencode] Updated {target_path} (protocol={args.protocol}, bridge={b_url}, "
            f"qwen-worker={initial_agent_model})"
        )
        if args.playwright:
            print("[opencode] Added Playwright MCP (@playwright/mcp@latest, codemode=false).")

        if not args.no_bridge_start:
            local_bridge.ensure_bridge_running(env_file)

        if _reload_opencode_best_effort():
            print("[opencode] Reloaded OpenCode background server configuration.")

        print("\nNext steps:")
        print(f"  opencode run --model {initial_agent_model} \"...\"")
        print("  qwen4-worker dispatch --harness opencode --task-name \"my-task\" --task \"...\"")
        return 0

    if args.action == "sync":
        if not args.project and not args.config_path:
            args.global_scope = True
        target_path = _resolve_target_path(args)
        res = sync_qwen_worker_route(
            env_file,
            target=args.target,
            config_path=target_path,
            dry_run=args.dry_run,
        )
        return 0 if res.get("ok") else 1

    if args.action == "status":
        oc_bin = shutil.which("opencode")
        oc_ver = "(not installed)"
        if oc_bin:
            proc = subprocess.run([oc_bin, "--version"], text=True, capture_output=True)
            oc_ver = (proc.stdout or proc.stderr).strip() or oc_bin
        print(f"OpenCode CLI : {oc_ver}")
        colab_ok, colab_reason = local_bridge.check_colab_alive(env_file, timeout=2.5)
        fb = local_bridge.resolve_openrouter_fallback_spec(env)
        print(f"Colab /health: {'ONLINE' if colab_ok else f'OFFLINE ({colab_reason})'}")
        print(
            f"Fallback     : {'ENABLED' if fb['enabled'] else 'DISABLED'} -> {fb['opencode_model']} "
            f"(bridge key={'configured' if fb['key_configured'] else 'not set; Layer 1 uses OpenCode account'})"
        )
        b_st = local_bridge.fetch_bridge_status(b_url)
        b_pid = local_bridge.read_bridge_pid()
        print(
            f"Local Bridge : {'RUNNING' if b_st else 'STOPPED'} at {b_url}"
            + (
                f" (pid={b_pid or 'external'}, route={b_st.get('active_route')}, upstream={b_st.get('upstream_base_url') or 'unconfigured'})"
                if b_st
                else ""
            )
        )
        proj_cfg = Path(args.project).expanduser().resolve() / "opencode.json"
        for label, path in (("Global config", GLOBAL_OPENCODE_CONFIG), ("Project config", proj_cfg)):
            if not path.exists():
                print(f"{label:<14}: (absent) {path}")
                continue
            try:
                data = load_json_config(path)
            except Exception as exc:
                print(f"{label:<14}: (invalid JSON: {exc}) {path}")
                continue
            provs = [k for k in (data.get("providers") or {}).keys() if k.startswith("qwen4")]
            qw_agent = (data.get("agents") or {}).get("qwen-worker")
            qw_model = qw_agent.get("model") if isinstance(qw_agent, dict) else None
            has_pw = "playwright" in ((data.get("mcp") or {}).get("servers") or {})
            print(
                f"{label:<14}: {path} | providers={provs or 'none'} | "
                f"qwen-worker={qw_model or False} | playwright_mcp={has_pw}"
            )
        return 0

    if args.action == "remove":
        target_path = _resolve_target_path(args)
        if not target_path.exists():
            print(f"[opencode] Config file does not exist: {target_path}")
            return 0
        existing = load_json_config(target_path)
        cleaned, removed = remove_qwen4_from_config(existing)
        if not removed:
            print(f"[opencode] No qwen4 entries found in {target_path}.")
            return 0
        target_path.write_text(json.dumps(cleaned, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[opencode] Removed {', '.join(removed)} from {target_path}.")
        _reload_opencode_best_effort()
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
