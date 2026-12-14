#!/usr/bin/env python3
"""
Headless Remote Bootstrap Script executed inside a Google Colab VM via `colab exec`.

Reads configuration from environment variables (passed via `colab exec --env`):
  - PROFILE            : profile name from /content/qwen4_runtime/profiles.yaml
  - COLAB_API_KEY      : strong Bearer / x-api-key secret (>= 16 chars)
  - USE_VLLM           : "1" to use vLLM FP8 on ultra-a100-80gb (optional)
  - HF_TOKEN           : optional Hugging Face token
  - LLAMA_CPP_RELEASE  : optional llama.cpp release tag override

Starts `llama-server` (or `vLLM`), `auth_compat_proxy.py`, and `cloudflared` as detached
background sessions (`start_new_session=True`), verifies health and HTTP 401 auth rejection,
and prints a structured `QWEN4_READY_JSON={...}` line for the host orchestrator.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request
from pathlib import Path

WORK_DIR = Path("/content/qwen4_runtime")
LOGS_DIR = WORK_DIR / "logs"
BIN_DIR = WORK_DIR / "bin"
MODELS_DIR = Path(os.environ.get("MODELS_DIR", "/content/qwen4_models"))
PROFILES_PATH = WORK_DIR / "profiles.yaml"
PROXY_SCRIPT = WORK_DIR / "auth_compat_proxy.py"

for d in (WORK_DIR, LOGS_DIR, BIN_DIR, MODELS_DIR):
    d.mkdir(parents=True, exist_ok=True)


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


def download_file(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[bootstrap] Using cached {dest.name}", flush=True)
        return
    print(f"[bootstrap] Downloading {dest.name} ...", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "local-to-colab-bootstrap/1.0"})
    with urllib.request.urlopen(req, timeout=180) as resp, dest.open("wb") as fh:
        shutil.copyfileobj(resp, fh)


def detect_gpu() -> tuple[str, float]:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    name, mem_mib = [p.strip() for p in out.splitlines()[0].split(",", 1)]
    return name, round(float(mem_mib) / 1024.0, 2)


def main() -> int:
    profile_name = os.environ.get("PROFILE", "pro-l4-24gb").strip()
    api_key = os.environ.get("COLAB_API_KEY", "").strip()
    use_vllm = os.environ.get("USE_VLLM", "0").strip() == "1"
    hf_token = os.environ.get("HF_TOKEN", "").strip()
    release_override = os.environ.get("LLAMA_CPP_RELEASE", "").strip()
    mtp_override = os.environ.get("COLAB_ENABLE_MTP", "").strip()
    spec_mode_override = os.environ.get("COLAB_SPEC_MODE", "").strip().lower()
    dflash_file_override = os.environ.get("COLAB_DFLASH_FILE", "").strip()
    effort_override = os.environ.get("COLAB_REASONING_EFFORT", "").strip().lower()
    vision_override = os.environ.get("COLAB_VISION", "").strip().lower()
    mmproj_file_override = os.environ.get("COLAB_MMPROJ_FILE", "").strip()
    mmproj_offload_override = os.environ.get("COLAB_MMPROJ_OFFLOAD", "").strip().lower()
    n_cpu_moe_override = os.environ.get("COLAB_N_CPU_MOE", "").strip()
    moe_cache_mib_override = os.environ.get("COLAB_MOE_CACHE_MIB", "").strip()
    moe_cache_cpu_share_override = os.environ.get("COLAB_MOE_CACHE_CPU_SHARE", "").strip()

    if len(api_key) < 16:
        raise RuntimeError("COLAB_API_KEY env var must be >= 16 chars.")
    if not PROFILES_PATH.exists() or not PROXY_SCRIPT.exists():
        raise FileNotFoundError(
            f"Missing uploaded runtime files in {WORK_DIR}. Expected profiles.yaml and auth_compat_proxy.py."
        )

    gpu_name, vram_gb = detect_gpu()
    print(f"[bootstrap] GPU detected: {gpu_name} ({vram_gb:.2f} GB VRAM)", flush=True)

    # Install Python dependencies cleanly
    pkgs = ["fastapi", "uvicorn", "httpx", "pyyaml", "huggingface_hub", "hf_transfer"]
    if use_vllm:
        pkgs.append("vllm")
    print(f"[bootstrap] Ensuring Python packages: {', '.join(pkgs)}", flush=True)
    if shutil.which("uv"):
        subprocess.check_call(["uv", "pip", "install", "--system", "-q", *pkgs])
    else:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *pkgs])

    import yaml
    from huggingface_hub import snapshot_download

    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    if not hf_token:
        # Prevent huggingface_hub from hanging 60s trying to query Colab UI's secret vault in headless exec
        os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    cfg = yaml.safe_load(PROFILES_PATH.read_text(encoding="utf-8"))
    defaults = cfg["defaults"]
    if profile_name not in cfg["profiles"]:
        raise ValueError(f"Unknown profile '{profile_name}'. Available: {list(cfg['profiles'].keys())}")
    prof = dict(cfg["profiles"][profile_name])
    served_model = str(prof.get("served_model_name") or defaults["served_model_name"])

    # Apply explicit runtime overrides forwarded by host CLI / .env
    if os.environ.get("COLAB_QUANT", "").strip():
        qdir = os.environ["COLAB_QUANT"].strip()
        prof["quant_dir"] = qdir
        quant_file = (prof.get("quant_files") or {}).get(qdir)
        if quant_file:
            prof["primary_file"] = str(quant_file["primary_file"])
            prof["allow_patterns"] = list(quant_file["allow_patterns"])
        else:
            prof["primary_file"] = f"{qdir}/Qwen4-35B-A3B-{qdir}-00001-of-00002.gguf"
            prof["allow_patterns"] = [f"{qdir}/*.gguf"]
    if os.environ.get("COLAB_CTX_SIZE", "").strip():
        prof["ctx_size"] = int(os.environ["COLAB_CTX_SIZE"])
    if os.environ.get("COLAB_PARALLEL", "").strip():
        prof["parallel"] = int(os.environ["COLAB_PARALLEL"])
    if os.environ.get("COLAB_BATCH_SIZE", "").strip():
        prof["batch_size"] = int(os.environ["COLAB_BATCH_SIZE"])
    if os.environ.get("COLAB_UBATCH_SIZE", "").strip():
        prof["ubatch_size"] = int(os.environ["COLAB_UBATCH_SIZE"])
    if os.environ.get("COLAB_LAZY_MODE", "").strip():
        prof["lazy_mode"] = os.environ["COLAB_LAZY_MODE"].strip().lower()
    if os.environ.get("COLAB_CACHE_KV", "").strip():
        kv = os.environ["COLAB_CACHE_KV"].strip().lower()
        prof["cache_type_k"] = kv
        prof["cache_type_v"] = kv
    if os.environ.get("COLAB_MTP_DRAFT_MAX", "").strip():
        prof["spec_draft_n_max"] = int(os.environ["COLAB_MTP_DRAFT_MAX"])

    print(
        f"[bootstrap] Profile: {profile_name} | quant={prof['quant_dir']} ctx={prof['ctx_size']} "
        f"parallel={prof['parallel']} lazy={prof['lazy_mode']} kv={prof['cache_type_k']}",
        flush=True,
    )
    # Fail fast BEFORE downloading multi-GB weights if the attached GPU physically lacks VRAM
    quant_min_vram = {
        "UD-IQ2_XXS": 13.0, "UD-IQ2_XS": 14.0, "UD-IQ2_S": 15.0,
        "UD-IQ3_XXS": 18.0, "UD-IQ3_S": 19.0, "UD-Q3_K_XL": 20.0,
        "UD-IQ4_XS": 21.0, "UD-Q4_K_M": 24.5, "UD-Q4_K_XL": 25.5,
        "UD-Q6_K_XL": 30.5, "UD-Q8_K_XL": 42.0,
    }
    required_vram = 60.0 if use_vllm else quant_min_vram.get(str(prof["quant_dir"]), float(prof["min_vram_gb"]))
    if vram_gb + 0.5 < required_vram:
        raise RuntimeError(
            f"GPU VRAM mismatch: '{prof['quant_dir']}' (profile '{profile_name}') needs >= {required_vram:.1f} GB VRAM, "
            f"but runtime only has {vram_gb:.2f} GB ({gpu_name}). Run `qwen4-worker up --recreate` to allocate the right GPU."
        )

    # Download cloudflared
    cf_bin = BIN_DIR / "cloudflared"
    download_file(
        "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64",
        cf_bin,
    )
    cf_bin.chmod(0o755)

    # Clean up any prior background server processes
    for pat in ("llama-server", "auth_compat_proxy.py", "cloudflared", "vllm.entrypoints"):
        subprocess.run(["pkill", "-f", pat], stderr=subprocess.DEVNULL)
    time.sleep(2)

    backend_host = str(defaults["backend_host"])
    backend_port = pick_free_port(backend_host, int(defaults["backend_port"]))
    proxy_host = str(defaults["proxy_host"])
    proxy_port = pick_free_port(proxy_host, int(defaults["proxy_port"]))
    if proxy_port == backend_port:
        proxy_port = pick_free_port(proxy_host, backend_port + 1)
    print(f"[bootstrap] Ports selected -> backend={backend_host}:{backend_port}, proxy={proxy_host}:{proxy_port}", flush=True)

    backend_env = os.environ.copy()
    sampling = dict(defaults["sampling"])
    if os.environ.get("COLAB_TEMP", "").strip():
        sampling["temperature"] = float(os.environ["COLAB_TEMP"])
    if os.environ.get("COLAB_TOP_P", "").strip():
        sampling["top_p"] = float(os.environ["COLAB_TOP_P"])
    if os.environ.get("COLAB_TOP_K", "").strip():
        sampling["top_k"] = int(os.environ["COLAB_TOP_K"])
    if os.environ.get("COLAB_PRESENCE_PENALTY", "").strip():
        sampling["presence_penalty"] = float(os.environ["COLAB_PRESENCE_PENALTY"])
    spec_cfg = defaults.get("speculative") or {}
    mtp_enabled = (
        (mtp_override != "0") if mtp_override else bool(spec_cfg.get("enabled", True))
    )
    spec_mode = spec_mode_override or str(prof.get("spec_mode") or spec_cfg.get("mode", "mtp")).strip().lower()
    if not mtp_enabled and not spec_mode_override:
        spec_mode = "off"
    elif spec_mode == "off":
        mtp_enabled = False
    if spec_mode not in ("mtp", "dflash2", "off"):
        raise ValueError(f"Invalid COLAB_SPEC_MODE='{spec_mode}'. Expected mtp, dflash2, or off.")
    dflash_file = dflash_file_override or str(
        prof.get("dflash_file") or spec_cfg.get("dflash2_file", "MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf")
    )
    n_cpu_moe = int(n_cpu_moe_override) if n_cpu_moe_override else int(prof.get("n_cpu_moe", 0) or 0)
    moe_cache_mib = int(moe_cache_mib_override) if moe_cache_mib_override else int(prof.get("moe_cache_mib", 0) or 0)
    moe_cache_cpu_share = (
        float(moe_cache_cpu_share_override)
        if moe_cache_cpu_share_override
        else (float(prof["moe_cache_cpu_share"]) if prof.get("moe_cache_cpu_share") not in (None, "") else None)
    )
    reasoning_effort = effort_override or str(defaults.get("reasoning_effort", "low")).strip().lower()
    if reasoning_effort not in ("xhigh", "high", "low", "off", "auto"):
        raise ValueError(
            f"Invalid COLAB_REASONING_EFFORT='{reasoning_effort}'. Must be xhigh, high, low, off, or auto."
        )
    vision_cfg = defaults.get("vision") or {}
    vision_enabled = (
        vision_override in ("1", "true", "yes", "on")
        if vision_override
        else bool(vision_cfg.get("enabled", False))
    )
    mmproj_file = mmproj_file_override or str(
        prof.get("mmproj_file") or vision_cfg.get("mmproj_file", "mmproj-F16.gguf")
    )
    mmproj_offload = (
        mmproj_offload_override in ("1", "true", "yes", "on")
        if mmproj_offload_override
        else bool(prof.get("mmproj_offload", vram_gb >= 36.0))
    )
    print(
        f"[bootstrap] Performance tuning -> spec={spec_mode} reasoning_effort={reasoning_effort} "
        f"lazy_mode={prof['lazy_mode']} parallel={prof['parallel']} "
        f"moe_cache={moe_cache_mib}MiB (n_cpu_moe={n_cpu_moe}) "
        f"vision={vision_enabled} (mmproj_offload={mmproj_offload})",
        flush=True,
    )

    if use_vllm:
        vcfg = prof.get("vllm_alternative")
        if not vcfg:
            raise ValueError(f"Profile '{profile_name}' has no vllm_alternative section.")
        backend_cmd = [
            sys.executable, "-m", "vllm.entrypoints.openai.api_server",
            "--model", str(vcfg["hf_repo"]),
            "--served-model-name", served_model,
            "--host", backend_host,
            "--port", str(backend_port),
            "--api-key", api_key,
            "--max-model-len", str(vcfg["max_model_len"]),
            "--gpu-memory-utilization", str(vcfg["gpu_memory_utilization"]),
            *[str(a) for a in vcfg.get("extra_args", [])],
        ]
        engine_label = "vllm"
    else:
        release_tag = release_override or str(defaults["llama_cpp_release"])
        cuda_variant = str(defaults["llama_cpp_cuda_variant"])
        llama_dir = BIN_DIR / f"llama-{release_tag}"
        llama_dir.mkdir(parents=True, exist_ok=True)
        base_url = f"https://github.com/ggml-org/llama.cpp/releases/download/{release_tag}"
        for archive in (
            f"llama-{release_tag}-bin-{cuda_variant}.tar.gz",
            f"cudart-llama-{release_tag}-bin-{cuda_variant}.tar.gz",
        ):
            tar_path = BIN_DIR / archive
            download_file(f"{base_url}/{archive}", tar_path)
            if not list(llama_dir.rglob("llama-server")) or "cudart" in archive:
                with tarfile.open(tar_path, "r:gz") as tf:
                    tf.extractall(llama_dir)

        server_matches = list(llama_dir.rglob("llama-server"))
        if not server_matches:
            raise RuntimeError(f"llama-server not found under {llama_dir}")
        server_bin = server_matches[0]
        server_bin.chmod(0o755)
        lib_dirs = sorted({str(p.parent) for p in llama_dir.rglob("*.so*")})
        if str(server_bin.parent) not in lib_dirs:
            lib_dirs.insert(0, str(server_bin.parent))
        backend_env["LD_LIBRARY_PATH"] = ":".join(lib_dirs + [backend_env.get("LD_LIBRARY_PATH", "")])

        repo_id = str(prof["hf_repo"])
        target_dir = MODELS_DIR / repo_id.replace("/", "__")
        allow_patterns = list(prof["allow_patterns"])
        if vision_enabled and mmproj_file not in allow_patterns:
            allow_patterns.append(mmproj_file)
        if spec_mode == "dflash2" and dflash_file not in allow_patterns:
            allow_patterns.append(dflash_file)
        print(f"[bootstrap] Fetching {repo_id} ({allow_patterns}) ...", flush=True)
        snapshot_download(
            repo_id=repo_id,
            local_dir=str(target_dir),
            allow_patterns=allow_patterns,
            token=hf_token or None,
        )
        primary_path = target_dir / str(prof["primary_file"])
        if not primary_path.exists():
            raise FileNotFoundError(f"Primary GGUF shard missing: {primary_path}")

        dflash_path: Path | None = None
        if spec_mode == "dflash2":
            candidate_df = target_dir / dflash_file
            if not candidate_df.exists():
                matches = list(target_dir.rglob(Path(dflash_file).name))
                candidate_df = matches[0] if matches else candidate_df
            if not candidate_df.exists():
                raise FileNotFoundError(
                    f"DFlash2 draft GGUF missing: {candidate_df} (requested COLAB_DFLASH_FILE={dflash_file})"
                )
            dflash_path = candidate_df
            print(f"[bootstrap] DFlash2 block-diffusion drafter ready: {dflash_path.name}", flush=True)

        mmproj_path: Path | None = None
        if vision_enabled:
            candidate_mmproj = target_dir / mmproj_file
            if not candidate_mmproj.exists():
                matches = list(target_dir.rglob(Path(mmproj_file).name))
                candidate_mmproj = matches[0] if matches else candidate_mmproj
            if not candidate_mmproj.exists():
                raise FileNotFoundError(
                    f"Vision projector GGUF missing: {candidate_mmproj} (requested COLAB_MMPROJ_FILE={mmproj_file})"
                )
            mmproj_path = candidate_mmproj
            print(
                f"[bootstrap] Vision projector ready: {mmproj_path.name} "
                f"(offload={'gpu' if mmproj_offload else 'cpu/--no-mmproj-offload'})",
                flush=True,
            )

        # Some GGUFs omit the unchanged 20B engram/PLE table; reuse an existing
        # compatible table via --ple instead of downloading a second full copy.
        ple_path = None
        ple_repo = str(prof.get("ple_hf_repo") or "").strip()
        if ple_repo:
            ple_target = MODELS_DIR / ple_repo.replace("/", "__")
            ple_patterns = prof.get("ple_allow_patterns") or [str(prof["ple_file"])]
            print(f"[bootstrap] Fetching PLE/engram {ple_repo} ({ple_patterns}) ...", flush=True)
            snapshot_download(
                repo_id=ple_repo,
                local_dir=str(ple_target),
                allow_patterns=ple_patterns,
                token=hf_token or None,
            )
            ple_path = ple_target / str(prof["ple_file"])
            if not ple_path.exists():
                raise FileNotFoundError(f"PLE/engram table missing: {ple_path}")

        effective_reasoning = "off" if reasoning_effort == "off" else str(prof["reasoning"])
        # llama.cpp recommends --load-mode none when CPU tensor overrides are used with lazy_mode=off
        has_cpu_override = bool(prof.get("override_tensors"))
        effective_load_mode = "none" if (prof["lazy_mode"] == "off" and has_cpu_override) else "mmap"
        backend_cmd = [
            str(server_bin),
            "--model", str(primary_path),
        ]
        if ple_path is not None:
            backend_cmd.extend(["--ple", str(ple_path)])
        if mmproj_path is not None:
            backend_cmd.extend(["--mmproj", str(mmproj_path)])
            if not mmproj_offload:
                backend_cmd.append("--no-mmproj-offload")
        backend_cmd.extend([
            "--alias", served_model,
            "--host", backend_host,
            "--port", str(backend_port),
            "--api-key", api_key,
            "--ctx-size", str(prof["ctx_size"]),
            "--batch-size", str(prof.get("batch_size", 2048)),
            "--ubatch-size", str(prof.get("ubatch_size", 512)),
            "--n-gpu-layers", str(prof["n_gpu_layers"]),
            "--parallel", str(prof["parallel"]),
            "--load-mode", effective_load_mode,
            "--lazy-mode", str(prof["lazy_mode"]),
            "--flash-attn", str(prof["flash_attn"]),
            "--cache-type-k", str(prof["cache_type_k"]),
            "--cache-type-v", str(prof["cache_type_v"]),
            "--fit", str(prof["fit"]),
            "--jinja",
            "--reasoning", effective_reasoning,
            "--reasoning-format", str(prof["reasoning_format"]),
            "--temp", str(sampling["temperature"]),
            "--top-p", str(sampling["top_p"]),
            "--top-k", str(sampling["top_k"]),
            "--min-p", str(sampling["min_p"]),
            "--presence-penalty", str(sampling["presence_penalty"]),
        ])
        if prof.get("kv_unified", True):
            backend_cmd.append("--kv-unified")
        if spec_mode == "dflash2" and dflash_path is not None:
            draft_n_max = int(
                prof.get("spec_draft_n_max", spec_cfg.get("dflash2_draft_n_max", 7))
            )
            backend_cmd.extend([
                "--spec-type", "draft-dflash2",
                "--spec-draft-model", str(dflash_path),
                "--spec-draft-ngl", "99",
                "--spec-draft-n-max", str(draft_n_max),
            ])
        elif spec_mode == "mtp" and mtp_enabled:
            spec_type = str(spec_cfg.get("type", "draft-mtp"))
            draft_n_max = int(prof.get("spec_draft_n_max", spec_cfg.get("draft_n_max", 3)))
            backend_cmd.extend(["--spec-type", spec_type, "--spec-draft-n-max", str(draft_n_max)])
        if n_cpu_moe >= 40:
            backend_cmd.append("--cpu-moe")
        elif n_cpu_moe > 0:
            backend_cmd.extend(["--n-cpu-moe", str(n_cpu_moe)])
        if moe_cache_mib > 0:
            backend_cmd.extend(["--moe-cache-mib", str(moe_cache_mib)])
        if moe_cache_cpu_share is not None:
            backend_cmd.extend(["--moe-cache-cpu-share", str(moe_cache_cpu_share)])
        if reasoning_effort in ("xhigh", "high", "low", "off"):
            backend_cmd.extend(["--chat-template-kwargs", json.dumps({"reasoning_effort": reasoning_effort})])
        for ot in prof.get("override_tensors", []):
            backend_cmd.extend(["-ot", str(ot)])
        for extra in prof.get("extra_args", []):
            backend_cmd.append(str(extra))
        engine_label = "llama_cpp"

    backend_log = LOGS_DIR / "backend.log"
    backend_proc = subprocess.Popen(
        backend_cmd,
        stdin=subprocess.DEVNULL,
        stdout=backend_log.open("w", encoding="utf-8"),
        stderr=subprocess.STDOUT,
        env=backend_env,
        start_new_session=True,
    )
    print(f"[bootstrap] Started {engine_label} (pid={backend_proc.pid}); loading model ...", flush=True)

    deadline = time.monotonic() + 600
    while time.monotonic() < deadline:
        if backend_proc.poll() is not None:
            print(backend_log.read_text(encoding="utf-8", errors="ignore")[-4000:], flush=True)
            raise RuntimeError(f"Backend exited early with code {backend_proc.returncode}")
        try:
            req = urllib.request.Request(
                f"http://{backend_host}:{backend_port}/health",
                headers={"Authorization": f"Bearer {api_key}", "x-api-key": api_key},
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                if resp.status == 200:
                    break
        except Exception:
            pass
        time.sleep(3)
    else:
        print(backend_log.read_text(encoding="utf-8", errors="ignore")[-4000:], flush=True)
        raise TimeoutError("Timed out waiting for inference backend readiness.")
    print("[bootstrap] Inference backend is READY!", flush=True)

    slot_ctx = int(prof["ctx_size"]) if prof.get("kv_unified", True) else max(4096, int(prof["ctx_size"]) // max(1, int(prof["parallel"])))
    proxy_env = os.environ.copy()
    proxy_env.update(
        {
            "UPSTREAM_BASE_URL": f"http://{backend_host}:{backend_port}",
            "UPSTREAM_API_KEY": api_key,
            "PROXY_API_KEY": api_key,
            "SERVED_MODEL_NAME": served_model,
            "ACTIVE_PROFILE": profile_name,
            "ACTIVE_ENGINE": engine_label,
            "PROXY_REASONING_EFFORT": reasoning_effort,
            "PROXY_MTP_ENABLED": "1" if (spec_mode != "off" and not use_vllm) else "0",
            "PROXY_SPEC_MODE": "off" if use_vllm else spec_mode,
            "PROXY_VISION_ENABLED": "1" if (vision_enabled and not use_vllm) else "0",
            "PROXY_MMPROJ_OFFLOAD": "1" if (vision_enabled and mmproj_offload and not use_vllm) else "0",
            "PROXY_SLOT_CTX_SIZE": str(slot_ctx),
            "PROXY_AUTO_PRUNE_OVERFLOW": "1",
            "PROXY_HOST": proxy_host,
            "PROXY_PORT": str(proxy_port),
            "PROXY_IDLE_TIMEOUT_MINUTES": os.environ.get("COLAB_IDLE_TIMEOUT_MINUTES", "0"),
        }
    )
    proxy_log = LOGS_DIR / "proxy.log"
    proxy_proc = subprocess.Popen(
        [sys.executable, str(PROXY_SCRIPT)],
        stdin=subprocess.DEVNULL,
        stdout=proxy_log.open("w", encoding="utf-8"),
        stderr=subprocess.STDOUT,
        env=proxy_env,
        start_new_session=True,
    )

    for _ in range(30):
        if proxy_proc.poll() is not None:
            print(proxy_log.read_text(encoding="utf-8", errors="ignore")[-2000:], flush=True)
            raise RuntimeError(f"Proxy exited early with code {proxy_proc.returncode}")
        try:
            req = urllib.request.Request(
                f"http://{proxy_host}:{proxy_port}/health",
                headers={"Authorization": f"Bearer {api_key}"},
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                if resp.status == 200:
                    print("[bootstrap] Auth proxy ready:", resp.read().decode("utf-8"), flush=True)
                    break
        except Exception:
            time.sleep(1)
    else:
        raise TimeoutError("Timed out waiting for auth proxy.")

    # Verify HTTP 401 unauthenticated rejection before opening tunnel
    try:
        urllib.request.urlopen(f"http://{proxy_host}:{proxy_port}/health", timeout=5)
        raise RuntimeError("SECURITY CHECK FAILED: /health succeeded without API key!")
    except urllib.error.HTTPError as e:
        if e.code != 401:
            raise RuntimeError(f"Expected 401 without key, got {e.code}")
    print("[bootstrap] Security check PASSED: unauthenticated requests rejected (HTTP 401).", flush=True)

    cf_log = LOGS_DIR / "cloudflared.log"
    cf_token = os.environ.get("CLOUDFLARE_TUNNEL_TOKEN", "").strip()
    cf_static_url = os.environ.get("CLOUDFLARE_TUNNEL_URL", "").strip().rstrip("/")
    public_url = ""
    cf_proc = None

    if cf_token and cf_static_url:
        print(f"[bootstrap] Starting named Cloudflare Tunnel -> {cf_static_url} ...", flush=True)
        cf_proc = subprocess.Popen(
            [str(cf_bin), "tunnel", "--no-autoupdate", "run", "--token", cf_token],
            stdin=subprocess.DEVNULL,
            stdout=cf_log.open("w", encoding="utf-8"),
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        time.sleep(4)
        if cf_proc.poll() is not None:
            print(cf_log.read_text(encoding="utf-8", errors="ignore")[-2000:], flush=True)
            raise RuntimeError(f"Named cloudflared tunnel exited early with code {cf_proc.returncode}")
        public_url = cf_static_url
    else:
        pat = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com")
        max_attempts = 4
        for attempt in range(1, max_attempts + 1):
            subprocess.run(["pkill", "-f", "cloudflared"], stderr=subprocess.DEVNULL)
            time.sleep(1)
            cf_proc = subprocess.Popen(
                [str(cf_bin), "tunnel", "--no-autoupdate", "--url", f"http://{proxy_host}:{proxy_port}"],
                stdin=subprocess.DEVNULL,
                stdout=cf_log.open("w", encoding="utf-8"),
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            for _ in range(30):
                if cf_proc.poll() is not None:
                    break
                m = pat.search(cf_log.read_text(encoding="utf-8", errors="ignore"))
                if m:
                    public_url = m.group(0)
                    break
                time.sleep(1)
            if public_url:
                break
            tail = cf_log.read_text(encoding="utf-8", errors="ignore")[-600:]
            print(f"[bootstrap] cloudflared attempt {attempt}/{max_attempts} failed: {tail.strip()}", flush=True)
            if attempt < max_attempts:
                backoff = attempt * 4
                print(f"[bootstrap] Retrying cloudflared quick tunnel in {backoff}s ...", flush=True)
                time.sleep(backoff)

        if not public_url:
            raise RuntimeError(
                "Cloudflare Quick Tunnel failed after retries (trycloudflare.com 429 rate-limit on shared Colab IP). "
                "Wait ~30s and retry `qwen4-worker up`, or set CLOUDFLARE_TUNNEL_TOKEN + CLOUDFLARE_TUNNEL_URL in .env "
                "for a permanent zero-429 Named Cloudflare Tunnel."
            )

    payload = {
        "profile": profile_name,
        "base_url": public_url,
        "served_model": served_model,
        "backend_port": backend_port,
        "proxy_port": proxy_port,
        "engine": engine_label,
        "spec_mode": "off" if use_vllm else spec_mode,
        "vision": vision_enabled and not use_vllm,
        "mmproj_offload": mmproj_offload if (vision_enabled and not use_vllm) else False,
        "gpu": gpu_name,
        "vram_gb": vram_gb,
        "pids": {
            "backend": backend_proc.pid,
            "proxy": proxy_proc.pid,
            "cloudflared": cf_proc.pid,
        },
    }
    print("QWEN4_READY_JSON=" + json.dumps(payload), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
