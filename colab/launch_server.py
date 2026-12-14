#!/usr/bin/env python3
"""
Profile-driven Qwen 4 Colab / Linux GPU Server Launcher.

Reads `config/profiles.yaml`, verifies available NVIDIA GPU VRAM, fetches prebuilt
`llama.cpp` CUDA binaries (or uses vLLM on A100/H100 80GB when requested), downloads
quantized Qwen 4 weights from Hugging Face, starts the inference engine + authenticated
Anthropic edge proxy, and opens a Cloudflare HTTPS tunnel.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path
from typing import Any

import yaml


ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_PROFILES_PATH = ROOT_DIR / "config" / "profiles.yaml"
DEFAULT_PROXY_SCRIPT = Path(__file__).resolve().parent / "auth_compat_proxy.py"


def pick_free_port(host: str, preferred: int) -> int:
    for p in (preferred, *range(preferred + 10, preferred + 100)):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind((host, p))
                return p
            except OSError:
                continue
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


def detect_gpu() -> tuple[str, float]:
    """Return (gpu_name, total_vram_gb) or ('none', 0.0) if nvidia-smi is unavailable."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        if not out:
            return ("none", 0.0)
        first_line = out.splitlines()[0]
        name, mem_mib = [p.strip() for p in first_line.split(",", 1)]
        return (name, round(float(mem_mib) / 1024.0, 2))
    except Exception:
        return ("none", 0.0)


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "local-to-colab-launcher/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, dest.open("wb") as fh:
        shutil.copyfileobj(resp, fh)


def ensure_llama_cpp(install_dir: Path, release_tag: str, cuda_variant: str) -> Path:
    """Download prebuilt official llama.cpp CUDA binaries + cudart libs."""
    bin_dir = install_dir / f"llama-{release_tag}"
    server_bin = None
    if bin_dir.exists():
        matches = list(bin_dir.rglob("llama-server"))
        if matches:
            server_bin = matches[0]
            return server_bin

    bin_dir.mkdir(parents=True, exist_ok=True)
    base = f"https://github.com/ggml-org/llama.cpp/releases/download/{release_tag}"
    archives = [
        f"llama-{release_tag}-bin-{cuda_variant}.tar.gz",
        f"cudart-llama-{release_tag}-bin-{cuda_variant}.tar.gz",
    ]
    for name in archives:
        tar_path = install_dir / name
        if not tar_path.exists():
            print(f"[setup] Downloading {name} ...")
            download_file(f"{base}/{name}", tar_path)
        print(f"[setup] Extracting {name} ...")
        with tarfile.open(tar_path, "r:gz") as tf:
            tf.extractall(bin_dir)

    matches = list(bin_dir.rglob("llama-server"))
    if not matches:
        raise RuntimeError(f"llama-server binary not found inside {bin_dir}")
    server_bin = matches[0]
    server_bin.chmod(0o755)
    return server_bin


def ensure_cloudflared(install_dir: Path) -> Path:
    existing = shutil.which("cloudflared")
    if existing:
        return Path(existing)
    cf_bin = install_dir / "cloudflared"
    if cf_bin.exists():
        cf_bin.chmod(0o755)
        return cf_bin
    url = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
    print("[setup] Downloading cloudflared ...")
    download_file(url, cf_bin)
    cf_bin.chmod(0o755)
    return cf_bin


def download_gguf_shards(
    profile: dict[str, Any],
    models_dir: Path,
    hf_token: str | None,
    *,
    mmproj_file: str = "",
) -> tuple[Path, Path | None]:
    from huggingface_hub import snapshot_download

    repo_id = profile["hf_repo"]
    allow_patterns = list(profile["allow_patterns"])
    if mmproj_file and mmproj_file not in allow_patterns:
        allow_patterns.append(mmproj_file)
    target_dir = models_dir / repo_id.replace("/", "__")
    print(f"[model] Downloading {repo_id} ({allow_patterns}) into {target_dir} ...")
    snapshot_download(
        repo_id=repo_id,
        local_dir=str(target_dir),
        allow_patterns=allow_patterns,
        token=hf_token or None,
    )
    primary = target_dir / profile["primary_file"]
    if not primary.exists():
        raise FileNotFoundError(f"Expected primary GGUF shard not found: {primary}")
    mmproj_path: Path | None = None
    if mmproj_file:
        mmproj_path = target_dir / mmproj_file
        if not mmproj_path.exists():
            matches = list(target_dir.rglob(Path(mmproj_file).name))
            mmproj_path = matches[0] if matches else mmproj_path
        if not mmproj_path.exists():
            raise FileNotFoundError(f"Expected vision projector GGUF not found: {mmproj_path}")
    return primary, mmproj_path


def build_llama_server_cmd(
    server_bin: Path,
    model_path: Path,
    profile: dict[str, Any],
    defaults: dict[str, Any],
    api_key: str,
    *,
    mtp_enabled: bool | None = None,
    spec_mode: str | None = None,
    dflash_path: Path | None = None,
    n_cpu_moe: int | None = None,
    moe_cache_mib: int | None = None,
    moe_cache_cpu_share: float | None = None,
    reasoning_effort: str | None = None,
    mmproj_path: Path | None = None,
    mmproj_offload: bool | None = None,
) -> list[str]:
    sampling = defaults["sampling"]
    spec_cfg = defaults.get("speculative") or {}
    use_mtp = bool(spec_cfg.get("enabled", True)) if mtp_enabled is None else mtp_enabled
    eff_spec_mode = (spec_mode or str(profile.get("spec_mode") or spec_cfg.get("mode", "mtp"))).strip().lower()
    if not use_mtp and spec_mode is None:
        eff_spec_mode = "off"
    effort = (reasoning_effort or str(defaults.get("reasoning_effort", "low"))).strip().lower()
    effective_reasoning = "off" if effort == "off" else str(profile["reasoning"])
    has_cpu_override = bool(profile.get("override_tensors"))
    effective_load_mode = "none" if (str(profile["lazy_mode"]) == "off" and has_cpu_override) else str(profile["load_mode"])
    cmd = [
        str(server_bin),
        "--model",
        str(model_path),
    ]
    if mmproj_path is not None:
        cmd.extend(["--mmproj", str(mmproj_path)])
        offload = bool(profile.get("mmproj_offload", False)) if mmproj_offload is None else mmproj_offload
        if not offload:
            cmd.append("--no-mmproj-offload")
    cmd.extend([
        "--alias",
        defaults["served_model_name"],
        "--host",
        str(defaults["backend_host"]),
        "--port",
        str(defaults["backend_port"]),
        "--api-key",
        api_key,
        "--ctx-size",
        str(profile["ctx_size"]),
        "--batch-size",
        str(profile.get("batch_size", 2048)),
        "--ubatch-size",
        str(profile.get("ubatch_size", 512)),
        "--n-gpu-layers",
        str(profile["n_gpu_layers"]),
        "--parallel",
        str(profile["parallel"]),
        "--load-mode",
        effective_load_mode,
        "--lazy-mode",
        str(profile["lazy_mode"]),
        "--flash-attn",
        str(profile["flash_attn"]),
        "--cache-type-k",
        str(profile["cache_type_k"]),
        "--cache-type-v",
        str(profile["cache_type_v"]),
        "--fit",
        str(profile["fit"]),
        "--jinja",
        "--reasoning",
        effective_reasoning,
        "--reasoning-format",
        str(profile["reasoning_format"]),
        "--temp",
        str(sampling["temperature"]),
        "--top-p",
        str(sampling["top_p"]),
        "--top-k",
        str(sampling["top_k"]),
        "--min-p",
        str(sampling["min_p"]),
        "--presence-penalty",
        str(sampling["presence_penalty"]),
    ])
    if profile.get("kv_unified", True):
        cmd.append("--kv-unified")
    if eff_spec_mode == "dflash2" and dflash_path is not None:
        draft_n_max = int(profile.get("spec_draft_n_max", spec_cfg.get("dflash2_draft_n_max", 7)))
        cmd.extend([
            "--spec-type", "draft-dflash2",
            "--spec-draft-model", str(dflash_path),
            "--spec-draft-ngl", "99",
            "--spec-draft-n-max", str(draft_n_max),
        ])
    elif eff_spec_mode != "off" and use_mtp:
        spec_type = str(spec_cfg.get("type", "draft-mtp"))
        draft_n_max = int(profile.get("spec_draft_n_max", spec_cfg.get("draft_n_max", 3)))
        cmd.extend(["--spec-type", spec_type, "--spec-draft-n-max", str(draft_n_max)])
    eff_n_cpu_moe = int(profile.get("n_cpu_moe", 0) or 0) if n_cpu_moe is None else int(n_cpu_moe)
    eff_moe_cache = int(profile.get("moe_cache_mib", 0) or 0) if moe_cache_mib is None else int(moe_cache_mib)
    if eff_n_cpu_moe >= 40:
        cmd.append("--cpu-moe")
    elif eff_n_cpu_moe > 0:
        cmd.extend(["--n-cpu-moe", str(eff_n_cpu_moe)])
    if eff_moe_cache > 0:
        cmd.extend(["--moe-cache-mib", str(eff_moe_cache)])
    if moe_cache_cpu_share is not None:
        cmd.extend(["--moe-cache-cpu-share", str(moe_cache_cpu_share)])
    if effort in ("xhigh", "high", "low", "off"):
        cmd.extend(["--chat-template-kwargs", json.dumps({"reasoning_effort": effort})])
    for ot in profile.get("override_tensors", []):
        cmd.extend(["-ot", str(ot)])
    for extra in profile.get("extra_args", []):
        cmd.append(str(extra))
    return cmd


def build_vllm_cmd(
    profile: dict[str, Any],
    defaults: dict[str, Any],
    api_key: str,
) -> list[str]:
    vllm_cfg = profile.get("vllm_alternative")
    if not vllm_cfg:
        raise ValueError("Selected profile does not define a vllm_alternative configuration.")
    cmd = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        str(vllm_cfg["hf_repo"]),
        "--served-model-name",
        str(defaults["served_model_name"]),
        "--host",
        str(defaults["backend_host"]),
        "--port",
        str(defaults["backend_port"]),
        "--api-key",
        api_key,
        "--max-model-len",
        str(vllm_cfg["max_model_len"]),
        "--gpu-memory-utilization",
        str(vllm_cfg["gpu_memory_utilization"]),
    ]
    cmd.extend([str(a) for a in vllm_cfg.get("extra_args", [])])
    return cmd


def wait_for_health(url: str, api_key: str, timeout_s: int = 420) -> None:
    deadline = time.monotonic() + timeout_s
    headers = {"Authorization": f"Bearer {api_key}", "x-api-key": api_key}
    while time.monotonic() < deadline:
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=5) as resp:
                if resp.status == 200:
                    return
        except Exception:
            pass
        time.sleep(2)
    raise TimeoutError(f"Timed out after {timeout_s}s waiting for {url}")


def start_cloudflared(cf_bin: Path, target_url: str, log_path: Path) -> tuple[subprocess.Popen[str], str]:
    log_fh = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(
        [str(cf_bin), "tunnel", "--no-autoupdate", "--url", target_url],
        stdout=log_fh,
        stderr=subprocess.STDOUT,
        text=True,
    )
    pattern = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com")
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"cloudflared exited early with code {proc.returncode}. See {log_path}")
        text = log_path.read_text(encoding="utf-8", errors="ignore")
        match = pattern.search(text)
        if match:
            return proc, match.group(0)
        time.sleep(1)
    raise TimeoutError(f"Could not extract trycloudflare.com URL from {log_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Launch Qwen 4 inference backend + auth proxy + tunnel")
    parser.add_argument("--profile", default=None, help="Profile name from config/profiles.yaml")
    parser.add_argument("--profiles-file", type=Path, default=DEFAULT_PROFILES_PATH)
    parser.add_argument("--work-dir", type=Path, default=Path("/content/qwen4_runtime"))
    parser.add_argument("--models-dir", type=Path, default=Path("/content/qwen4_models"))
    parser.add_argument("--api-key", default=os.environ.get("COLAB_API_KEY", ""))
    parser.add_argument("--hf-token", default=os.environ.get("HF_TOKEN", ""))
    parser.add_argument("--use-vllm", action="store_true", help="Use vLLM FP8 backend on ultra-a100-80gb")
    parser.add_argument("--vision", action="store_true", help="Enable Qwen 4 multimodal vision projector (--mmproj)")
    parser.add_argument("--mmproj-file", default="", help="Override mmproj GGUF filename (default: mmproj-F16.gguf)")
    parser.add_argument("--mmproj-offload", dest="mmproj_offload", action="store_true", default=None, help="Offload vision projector to GPU")
    parser.add_argument("--no-mmproj-offload", dest="mmproj_offload", action="store_false", help="Run vision projector on CPU (0 VRAM)")
    parser.add_argument("--no-tunnel", action="store_true", help="Skip cloudflared tunnel (local test mode)")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.profiles_file.read_text(encoding="utf-8"))
    defaults = dict(cfg["defaults"])
    defaults["backend_port"] = pick_free_port(str(defaults["backend_host"]), int(defaults["backend_port"]))
    defaults["proxy_port"] = pick_free_port(str(defaults["proxy_host"]), int(defaults["proxy_port"]))
    if defaults["proxy_port"] == defaults["backend_port"]:
        defaults["proxy_port"] = pick_free_port(str(defaults["proxy_host"]), int(defaults["backend_port"]) + 1)
    profile_name = args.profile or cfg["default_profile"]
    if profile_name not in cfg["profiles"]:
        raise SystemExit(f"Unknown profile '{profile_name}'. Available: {list(cfg['profiles'].keys())}")
    profile = cfg["profiles"][profile_name]

    gpu_name, vram_gb = detect_gpu()
    print(f"[gpu] Detected: {gpu_name} ({vram_gb:.2f} GB VRAM)")
    if vram_gb > 0 and vram_gb + 0.5 < float(profile["min_vram_gb"]):
        print(
            f"[WARN] Profile '{profile_name}' expects >= {profile['min_vram_gb']} GB VRAM, "
            f"but detected {vram_gb:.2f} GB. Risk of OOM!",
            file=sys.stderr,
        )

    api_key = args.api_key.strip() or ("qwen4_" + secrets.token_urlsafe(36))
    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.models_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = args.work_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    procs: list[subprocess.Popen[Any]] = []

    def _cleanup(*_args: Any) -> None:
        for p in reversed(procs):
            if p.poll() is None:
                p.terminate()
        time.sleep(2)
        for p in reversed(procs):
            if p.poll() is None:
                p.kill()

    signal.signal(signal.SIGTERM, _cleanup)
    signal.signal(signal.SIGINT, _cleanup)

    try:
        if args.use_vllm:
            backend_cmd = build_vllm_cmd(profile, defaults, api_key)
            backend_env = os.environ.copy()
            engine_label = "vllm"
        else:
            server_bin = ensure_llama_cpp(
                args.work_dir / "bin",
                defaults["llama_cpp_release"],
                defaults["llama_cpp_cuda_variant"],
            )
            vision_cfg = defaults.get("vision") or {}
            vision_enabled = bool(args.vision or os.environ.get("COLAB_VISION", "").strip().lower() in ("1", "true", "yes"))
            mmproj_name = (
                args.mmproj_file
                or os.environ.get("COLAB_MMPROJ_FILE", "").strip()
                or str(profile.get("mmproj_file") or vision_cfg.get("mmproj_file", "mmproj-F16.gguf"))
            )
            model_path, mmproj_path = download_gguf_shards(
                profile,
                args.models_dir,
                args.hf_token,
                mmproj_file=mmproj_name if vision_enabled else "",
            )
            backend_cmd = build_llama_server_cmd(
                server_bin,
                model_path,
                profile,
                defaults,
                api_key,
                mmproj_path=mmproj_path,
                mmproj_offload=args.mmproj_offload,
            )
            backend_env = os.environ.copy()
            llama_root = server_bin.parent.parent if server_bin.parent.name == "bin" else server_bin.parent
            lib_dirs = sorted({str(p.parent) for p in llama_root.rglob("*.so*")})
            if str(server_bin.parent) not in lib_dirs:
                lib_dirs.insert(0, str(server_bin.parent))
            backend_env["LD_LIBRARY_PATH"] = ":".join(lib_dirs + [backend_env.get("LD_LIBRARY_PATH", "")])
            engine_label = "llama_cpp"

        backend_log = logs_dir / "backend.log"
        print(f"[backend] Starting {engine_label} on {defaults['backend_host']}:{defaults['backend_port']} ...")
        backend_proc = subprocess.Popen(
            backend_cmd,
            stdout=backend_log.open("w", encoding="utf-8"),
            stderr=subprocess.STDOUT,
            env=backend_env,
        )
        procs.append(backend_proc)

        backend_health = f"http://{defaults['backend_host']}:{defaults['backend_port']}/health"
        print(f"[backend] Waiting for readiness ({backend_health}) — inspect {backend_log} if slow ...")
        wait_for_health(backend_health, api_key, timeout_s=600)
        print("[backend] Inference engine is READY.")

        slot_ctx = int(profile["ctx_size"]) if profile.get("kv_unified", True) else max(4096, int(profile["ctx_size"]) // max(1, int(profile["parallel"])))
        proxy_env = os.environ.copy()
        proxy_env.update(
            {
                "UPSTREAM_BASE_URL": f"http://{defaults['backend_host']}:{defaults['backend_port']}",
                "UPSTREAM_API_KEY": api_key,
                "PROXY_API_KEY": api_key,
                "SERVED_MODEL_NAME": str(defaults["served_model_name"]),
                "ACTIVE_PROFILE": profile_name,
                "ACTIVE_ENGINE": engine_label,
                "PROXY_REASONING_EFFORT": str(defaults.get("reasoning_effort", "low")),
                "PROXY_MTP_ENABLED": "1" if (defaults.get("speculative") or {}).get("enabled", True) else "0",
                "PROXY_SLOT_CTX_SIZE": str(slot_ctx),
                "PROXY_AUTO_PRUNE_OVERFLOW": "1",
                "PROXY_HOST": str(defaults["proxy_host"]),
                "PROXY_PORT": str(defaults["proxy_port"]),
            }
        )
        proxy_log = logs_dir / "proxy.log"
        proxy_proc = subprocess.Popen(
            [sys.executable, str(DEFAULT_PROXY_SCRIPT)],
            stdout=proxy_log.open("w", encoding="utf-8"),
            stderr=subprocess.STDOUT,
            env=proxy_env,
        )
        procs.append(proxy_proc)

        proxy_health = f"http://{defaults['proxy_host']}:{defaults['proxy_port']}/health"
        wait_for_health(proxy_health, api_key, timeout_s=30)
        print(f"[proxy] Auth & Anthropic compat proxy is READY on {proxy_health}")

        public_url = f"http://{defaults['proxy_host']}:{defaults['proxy_port']}"
        if not args.no_tunnel:
            cf_bin = ensure_cloudflared(args.work_dir / "bin")
            cf_proc, public_url = start_cloudflared(
                cf_bin,
                f"http://{defaults['proxy_host']}:{defaults['proxy_port']}",
                logs_dir / "cloudflared.log",
            )
            procs.append(cf_proc)

        print("\n" + "=" * 76)
        print("QWEN 4 AUTHENTICATED ANTHROPIC ENDPOINT IS LIVE")
        print("=" * 76)
        print(f"COLAB_PROFILE={profile_name}")
        print(f"COLAB_API_BASE_URL={public_url}")
        print(f"COLAB_API_KEY={api_key}")
        print(f"COLAB_SERVED_MODEL={defaults['served_model_name']}")
        print("=" * 76 + "\n")

        while True:
            for p in procs:
                if p.poll() is not None:
                    raise RuntimeError(f"Child process exited unexpectedly (code={p.returncode})")
            time.sleep(5)
    except KeyboardInterrupt:
        print("\n[shutdown] Stopping Qwen 4 server stack ...")
    finally:
        _cleanup()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
