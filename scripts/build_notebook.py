#!/usr/bin/env python3
"""
Generate the self-contained Google Colab notebook `colab/qwen4_colab_server.ipynb`
directly from `config/profiles.yaml` and `colab/auth_compat_proxy.py` so there is
zero configuration drift between the repo and the notebook.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
PROFILES_PATH = ROOT_DIR / "config" / "profiles.yaml"
PROXY_PATH = ROOT_DIR / "colab" / "auth_compat_proxy.py"
OUTPUT_NOTEBOOK = ROOT_DIR / "colab" / "qwen4_colab_server.ipynb"


def md_cell(source: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in source.strip("\n").splitlines()],
    }


def code_cell(source: str, cell_view: str | None = None) -> dict:
    meta: dict = {}
    if cell_view:
        meta["cellView"] = cell_view
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": meta,
        "outputs": [],
        "source": [line + "\n" for line in source.strip("\n").splitlines()],
    }


def build_notebook() -> dict:
    profiles_yaml = PROFILES_PATH.read_text(encoding="utf-8")
    proxy_py = PROXY_PATH.read_text(encoding="utf-8")

    cells = [
        md_cell(
            """
# Local-to-Colab Qwen 4 Authenticated Inference Server (Anthropic `/v1/messages` Compatible)

This self-contained notebook deploys **quantized `Qwen/Qwen4-35B-A3B`** on Google Colab and exposes an **authenticated HTTPS Anthropic Messages API endpoint** (`POST /v1/messages` with SSE streaming and tool calling) for your local **Podman Claude Code CLI Worker**.

### Quick Start
1. In Google Colab, go to **Runtime → Change runtime type** and select your GPU matching the profile below (`L4` for `pro-l4-24gb`, `T4` for `free-t4-16gb`, or `A100` for `pro-a100-40gb` / `ultra-a100-80gb`).
2. Configure **Cell 1** (select `PROFILE` and optionally paste your `COLAB_API_KEY` from local `.env`, or leave blank to auto-generate a strong random key).
3. Click **Runtime → Run all**.
4. Copy the printed `COLAB_API_BASE_URL` and `COLAB_API_KEY` into your local `.env` file and run `make health` and `make smoke-test`.
"""
        ),
        code_cell(
            """
#@title 1. Configuration & Profile Selection { display-mode: "form" }
PROFILE = "pro-l4-24gb"  #@param ["pro-l4-24gb", "free-t4-16gb", "pro-a100-40gb", "ultra-a100-80gb"]
REASONING_EFFORT = "low"  #@param ["low", "high", "xhigh", "off", "auto"]
ENABLE_MTP_SPECULATIVE = True  #@param {type:"boolean"}
IDLE_TIMEOUT_MINUTES = 0  #@param [0, 15, 30, 45, 60, 90, 120] {type:"raw"}
CUSTOM_API_KEY = ""  #@param {type:"string"}
CLOUDFLARE_TUNNEL_TOKEN = ""  #@param {type:"string"}
CLOUDFLARE_TUNNEL_URL = ""  #@param {type:"string"}
USE_GOOGLE_DRIVE_CACHE = False  #@param {type:"boolean"}
USE_VLLM_FOR_A100_80GB = False  #@param {type:"boolean"}
HF_TOKEN_OVERRIDE = ""  #@param {type:"string"}
LLAMA_CPP_RELEASE_OVERRIDE = ""  #@param {type:"string"}

import os
import secrets
from pathlib import Path

WORK_DIR = Path("/content/qwen4_runtime")
WORK_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR = WORK_DIR / "logs"
LOGS_DIR.mkdir(parents=True, exist_ok=True)

if USE_GOOGLE_DRIVE_CACHE:
    from google.colab import drive
    drive.mount("/content/drive")
    MODELS_DIR = Path("/content/drive/MyDrive/qwen4_models_cache")
else:
    MODELS_DIR = Path("/content/qwen4_models")
MODELS_DIR.mkdir(parents=True, exist_ok=True)

API_KEY = CUSTOM_API_KEY.strip()
if not API_KEY:
    # Check Colab Secrets if available, else generate a strong 256-bit key
    try:
        from google.colab import userdata
        API_KEY = (userdata.get("COLAB_API_KEY") or "").strip()
    except Exception:
        API_KEY = ""
if not API_KEY:
    API_KEY = "qwen4_" + secrets.token_urlsafe(36)

HF_TOKEN = HF_TOKEN_OVERRIDE.strip()
if not HF_TOKEN:
    try:
        from google.colab import userdata
        HF_TOKEN = (userdata.get("HF_TOKEN") or "").strip()
    except Exception:
        HF_TOKEN = ""

CF_TOKEN = CLOUDFLARE_TUNNEL_TOKEN.strip()
CF_STATIC_URL = CLOUDFLARE_TUNNEL_URL.strip().rstrip("/")
if not CF_TOKEN:
    try:
        from google.colab import userdata
        CF_TOKEN = (userdata.get("CLOUDFLARE_TUNNEL_TOKEN") or "").strip()
        CF_STATIC_URL = CF_STATIC_URL or (userdata.get("CLOUDFLARE_TUNNEL_URL") or "").strip().rstrip("/")
    except Exception:
        pass

IDLE_TIMEOUT_MINUTES = max(0, int(IDLE_TIMEOUT_MINUTES or 0))

print(f"Selected profile : {PROFILE}")
print(f"Models directory : {MODELS_DIR}")
print(f"API key ready    : {API_KEY[:10]}... (len={len(API_KEY)})")
print(f"Idle auto-stop   : {f'{IDLE_TIMEOUT_MINUTES} min' if IDLE_TIMEOUT_MINUTES > 0 else 'disabled (0)'}")
print(f"Cloudflare mode  : {'named (' + CF_STATIC_URL + ')' if (CF_TOKEN and CF_STATIC_URL) else 'quick (trycloudflare.com)'}")
print(f"Use vLLM (80GB)  : {USE_VLLM_FOR_A100_80GB}")
""",
            cell_view="both",
        ),
        code_cell(
            f"""
#@title 2. Write Embedded Profile Config & Edge Auth Proxy
from pathlib import Path

PROFILES_YAML = {profiles_yaml!r}
PROXY_PY = {proxy_py!r}

(WORK_DIR / "profiles.yaml").write_text(PROFILES_YAML, encoding="utf-8")
(WORK_DIR / "auth_compat_proxy.py").write_text(PROXY_PY, encoding="utf-8")
print("Wrote profiles.yaml and auth_compat_proxy.py to", WORK_DIR)
"""
        ),
        code_cell(
            """
#@title 3. GPU Verification & Dependency Setup
import subprocess
import sys
import yaml

gpu_info = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
    text=True,
).strip()
print("Detected GPU:", gpu_info)

mem_mib = float(
    subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
        text=True,
    ).strip().splitlines()[0]
)
vram_gb = round(mem_mib / 1024.0, 2)

CFG = yaml.safe_load((WORK_DIR / "profiles.yaml").read_text(encoding="utf-8"))
DEFAULTS = CFG["defaults"]
PROF = CFG["profiles"][PROFILE]
SERVED_MODEL = DEFAULTS["served_model_name"]

print(f"Profile details  : {PROF['description']}")
print(f"Detected VRAM    : {vram_gb:.2f} GB (Profile minimum: {PROF['min_vram_gb']} GB)")
if vram_gb + 0.5 < float(PROF["min_vram_gb"]):
    raise RuntimeError(
        f"Selected profile '{PROFILE}' requires >= {PROF['min_vram_gb']} GB VRAM, "
        f"but this Colab runtime only has {vram_gb:.2f} GB ({gpu_info}). "
        f"Switch runtime GPU or choose a smaller profile (e.g. free-t4-16gb)."
    )

pkgs = ["fastapi", "uvicorn", "httpx", "pyyaml", "huggingface_hub", "hf_transfer"]
if USE_VLLM_FOR_A100_80GB:
    if PROFILE != "ultra-a100-80gb":
        raise RuntimeError("USE_VLLM_FOR_A100_80GB is only supported with profile='ultra-a100-80gb'.")
    pkgs.append("vllm")

subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *pkgs])
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
print("Python dependencies installed successfully.")
"""
        ),
        code_cell(
            """
#@title 4. Download Prebuilt CUDA Inference Engine, Qwen 4 Weights & Cloudflared
import shutil
import tarfile
import urllib.request
from pathlib import Path
from huggingface_hub import snapshot_download

BIN_DIR = WORK_DIR / "bin"
BIN_DIR.mkdir(parents=True, exist_ok=True)


def _download(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"Using cached {dest.name}")
        return
    print(f"Downloading {url} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "local-to-colab/1.0"})
    with urllib.request.urlopen(req, timeout=180) as r, dest.open("wb") as f:
        shutil.copyfileobj(r, f)


# 1. Install cloudflared binary
CLOUDFLARED_BIN = BIN_DIR / "cloudflared"
_download(
    "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64",
    CLOUDFLARED_BIN,
)
CLOUDFLARED_BIN.chmod(0o755)

LLAMA_SERVER_BIN = None
LLAMA_LIB_DIRS = []
MODEL_PRIMARY_PATH = None

if not USE_VLLM_FOR_A100_80GB:
    # 2. Install prebuilt llama.cpp CUDA 12.8 binaries (no compilation needed!)
    release_tag = LLAMA_CPP_RELEASE_OVERRIDE.strip() or DEFAULTS["llama_cpp_release"]
    cuda_variant = DEFAULTS["llama_cpp_cuda_variant"]
    llama_dir = BIN_DIR / f"llama-{release_tag}"
    llama_dir.mkdir(parents=True, exist_ok=True)
    base_url = f"https://github.com/ggml-org/llama.cpp/releases/download/{release_tag}"
    for archive_name in (
        f"llama-{release_tag}-bin-{cuda_variant}.tar.gz",
        f"cudart-llama-{release_tag}-bin-{cuda_variant}.tar.gz",
    ):
        tar_path = BIN_DIR / archive_name
        _download(f"{base_url}/{archive_name}", tar_path)
        with tarfile.open(tar_path, "r:gz") as tf:
            tf.extractall(llama_dir)

    server_matches = list(llama_dir.rglob("llama-server"))
    if not server_matches:
        raise RuntimeError(f"llama-server not found under {llama_dir}")
    LLAMA_SERVER_BIN = server_matches[0]
    LLAMA_SERVER_BIN.chmod(0o755)
    LLAMA_LIB_DIRS = sorted({str(p.parent) for p in llama_dir.rglob("*.so*")})
    if str(LLAMA_SERVER_BIN.parent) not in LLAMA_LIB_DIRS:
        LLAMA_LIB_DIRS.insert(0, str(LLAMA_SERVER_BIN.parent))
    print("llama-server ready:", LLAMA_SERVER_BIN)
    print("CUDA lib dirs     :", LLAMA_LIB_DIRS)

    # 3. Download quantized Qwen 4 GGUF shards
    repo_id = PROF["hf_repo"]
    target_dir = MODELS_DIR / repo_id.replace("/", "__")
    print(f"Downloading {repo_id} patterns={PROF['allow_patterns']} -> {target_dir} ...")
    snapshot_download(
        repo_id=repo_id,
        local_dir=str(target_dir),
        allow_patterns=PROF["allow_patterns"],
        token=HF_TOKEN or None,
    )
    MODEL_PRIMARY_PATH = target_dir / PROF["primary_file"]
    if not MODEL_PRIMARY_PATH.exists():
        raise FileNotFoundError(f"Primary GGUF shard missing: {MODEL_PRIMARY_PATH}")
    print("Primary GGUF shard ready:", MODEL_PRIMARY_PATH)
else:
    print("vLLM mode selected — model will load directly from", PROF["vllm_alternative"]["hf_repo"])
"""
        ),
        code_cell(
            """
#@title 5. Start Qwen 4 Backend, Authenticated Edge Proxy & Cloudflare HTTPS Tunnel
import json
import os
import re
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request


def _pick_free_port(host: str, preferred: int) -> int:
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


# Clean up any prior background server processes from earlier cell runs
for pat in ("llama-server", "auth_compat_proxy.py", "cloudflared", "vllm.entrypoints"):
    subprocess.run(["pkill", "-f", pat], stderr=subprocess.DEVNULL)
time.sleep(2)

BACKEND_HOST = str(DEFAULTS["backend_host"])
BACKEND_PORT = _pick_free_port(BACKEND_HOST, int(DEFAULTS["backend_port"]))
PROXY_HOST = str(DEFAULTS["proxy_host"])
PROXY_PORT = _pick_free_port(PROXY_HOST, int(DEFAULTS["proxy_port"]))
if PROXY_PORT == BACKEND_PORT:
    PROXY_PORT = _pick_free_port(PROXY_HOST, BACKEND_PORT + 1)
print(f"Bound ports -> backend={BACKEND_HOST}:{BACKEND_PORT}, proxy={PROXY_HOST}:{PROXY_PORT}")
SAMPLING = DEFAULTS["sampling"]

backend_env = os.environ.copy()
if USE_VLLM_FOR_A100_80GB:
    vcfg = PROF["vllm_alternative"]
    backend_cmd = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", str(vcfg["hf_repo"]),
        "--served-model-name", SERVED_MODEL,
        "--host", BACKEND_HOST,
        "--port", str(BACKEND_PORT),
        "--api-key", API_KEY,
        "--max-model-len", str(vcfg["max_model_len"]),
        "--gpu-memory-utilization", str(vcfg["gpu_memory_utilization"]),
        *[str(x) for x in vcfg.get("extra_args", [])],
    ]
    engine_label = "vllm"
else:
    backend_env["LD_LIBRARY_PATH"] = ":".join(LLAMA_LIB_DIRS + [backend_env.get("LD_LIBRARY_PATH", "")])
    spec_cfg = DEFAULTS.get("speculative") or {}
    effective_reasoning = "off" if REASONING_EFFORT == "off" else str(PROF["reasoning"])
    has_cpu_override = bool(PROF.get("override_tensors"))
    effective_load_mode = "none" if (str(PROF["lazy_mode"]) == "off" and has_cpu_override) else str(PROF["load_mode"])
    backend_cmd = [
        str(LLAMA_SERVER_BIN),
        "--model", str(MODEL_PRIMARY_PATH),
        "--alias", SERVED_MODEL,
        "--host", BACKEND_HOST,
        "--port", str(BACKEND_PORT),
        "--api-key", API_KEY,
        "--ctx-size", str(PROF["ctx_size"]),
        "--batch-size", str(PROF.get("batch_size", 2048)),
        "--ubatch-size", str(PROF.get("ubatch_size", 512)),
        "--n-gpu-layers", str(PROF["n_gpu_layers"]),
        "--parallel", str(PROF["parallel"]),
        "--load-mode", effective_load_mode,
        "--lazy-mode", str(PROF["lazy_mode"]),
        "--flash-attn", str(PROF["flash_attn"]),
        "--cache-type-k", str(PROF["cache_type_k"]),
        "--cache-type-v", str(PROF["cache_type_v"]),
        "--fit", str(PROF["fit"]),
        "--jinja",
        "--reasoning", effective_reasoning,
        "--reasoning-format", str(PROF["reasoning_format"]),
        "--temp", str(SAMPLING["temperature"]),
        "--top-p", str(SAMPLING["top_p"]),
        "--top-k", str(SAMPLING["top_k"]),
        "--min-p", str(SAMPLING["min_p"]),
        "--presence-penalty", str(SAMPLING["presence_penalty"]),
    ]
    if PROF.get("kv_unified", True):
        backend_cmd.append("--kv-unified")
    if ENABLE_MTP_SPECULATIVE:
        spec_type = str(spec_cfg.get("type", "draft-mtp"))
        draft_n_max = int(PROF.get("spec_draft_n_max", spec_cfg.get("draft_n_max", 3)))
        backend_cmd.extend(["--spec-type", spec_type, "--spec-draft-n-max", str(draft_n_max)])
    if REASONING_EFFORT in ("xhigh", "high", "low", "off"):
        backend_cmd.extend(["--chat-template-kwargs", json.dumps({"reasoning_effort": REASONING_EFFORT})])
    for ot in PROF.get("override_tensors", []):
        backend_cmd.extend(["-ot", str(ot)])
    for extra in PROF.get("extra_args", []):
        backend_cmd.append(str(extra))
    engine_label = "llama_cpp"

backend_log_path = LOGS_DIR / "backend.log"
backend_proc = subprocess.Popen(
    backend_cmd,
    stdout=backend_log_path.open("w", encoding="utf-8"),
    stderr=subprocess.STDOUT,
    env=backend_env,
)
print(f"Started {engine_label} (pid={backend_proc.pid}); waiting for model load ...")

deadline = time.monotonic() + 600
backend_ready = False
while time.monotonic() < deadline:
    if backend_proc.poll() is not None:
        print(backend_log_path.read_text(encoding="utf-8", errors="ignore")[-4000:])
        raise RuntimeError(f"Backend exited early with code {backend_proc.returncode}")
    try:
        req = urllib.request.Request(
            f"http://{BACKEND_HOST}:{BACKEND_PORT}/health",
            headers={"Authorization": f"Bearer {API_KEY}", "x-api-key": API_KEY},
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            if resp.status == 200:
                backend_ready = True
                break
    except Exception:
        pass
    time.sleep(3)

if not backend_ready:
    print(backend_log_path.read_text(encoding="utf-8", errors="ignore")[-4000:])
    raise TimeoutError("Timed out waiting for inference backend to become healthy.")
print("Backend is READY!")

# Start authenticated Anthropic compatibility edge proxy
proxy_env = os.environ.copy()
proxy_env.update({
    "UPSTREAM_BASE_URL": f"http://{BACKEND_HOST}:{BACKEND_PORT}",
    "UPSTREAM_API_KEY": API_KEY,
    "PROXY_API_KEY": API_KEY,
    "SERVED_MODEL_NAME": SERVED_MODEL,
    "ACTIVE_PROFILE": PROFILE,
    "ACTIVE_ENGINE": engine_label,
    "PROXY_REASONING_EFFORT": REASONING_EFFORT,
    "PROXY_MTP_ENABLED": "1" if ENABLE_MTP_SPECULATIVE else "0",
    "PROXY_SLOT_CTX_SIZE": str(PROF["ctx_size"] if PROF.get("kv_unified", True) else max(4096, int(PROF["ctx_size"]) // max(1, int(PROF["parallel"])))),
    "PROXY_AUTO_PRUNE_OVERFLOW": "1",
    "PROXY_IDLE_TIMEOUT_MINUTES": str(IDLE_TIMEOUT_MINUTES),
    "PROXY_HOST": PROXY_HOST,
    "PROXY_PORT": str(PROXY_PORT),
})
proxy_log_path = LOGS_DIR / "proxy.log"
proxy_proc = subprocess.Popen(
    [sys.executable, str(WORK_DIR / "auth_compat_proxy.py")],
    stdout=proxy_log_path.open("w", encoding="utf-8"),
    stderr=subprocess.STDOUT,
    env=proxy_env,
)

for _ in range(30):
    if proxy_proc.poll() is not None:
        print(proxy_log_path.read_text(encoding="utf-8", errors="ignore")[-2000:])
        raise RuntimeError(f"Proxy exited early with code {proxy_proc.returncode}")
    try:
        req = urllib.request.Request(
            f"http://{PROXY_HOST}:{PROXY_PORT}/health",
            headers={"Authorization": f"Bearer {API_KEY}"},
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            if resp.status == 200:
                print("Proxy health:", resp.read().decode("utf-8"))
                break
    except Exception:
        time.sleep(1)
else:
    raise TimeoutError("Timed out waiting for auth proxy.")

# Verify unauthenticated rejection locally before exposing tunnel
try:
    urllib.request.urlopen(f"http://{PROXY_HOST}:{PROXY_PORT}/health", timeout=5)
    raise RuntimeError("SECURITY CHECK FAILED: /health succeeded without API key!")
except urllib.error.HTTPError as e:
    assert e.code == 401, f"Expected 401 without key, got {e.code}"
    print("Security self-check PASSED: unauthenticated /health rejected with HTTP 401.")

# Start Cloudflare Tunnel (Named Tunnel if configured, else Quick Tunnel with 429 retry backoff)
cf_log_path = LOGS_DIR / "cloudflared.log"
PUBLIC_URL = None
cf_proc = None

if CF_TOKEN and CF_STATIC_URL:
    print(f"Starting named Cloudflare Tunnel -> {CF_STATIC_URL} ...")
    cf_proc = subprocess.Popen(
        [str(CLOUDFLARED_BIN), "tunnel", "--no-autoupdate", "run", "--token", CF_TOKEN],
        stdout=cf_log_path.open("w", encoding="utf-8"),
        stderr=subprocess.STDOUT,
    )
    time.sleep(4)
    if cf_proc.poll() is not None:
        print(cf_log_path.read_text(encoding="utf-8", errors="ignore")[-2000:])
        raise RuntimeError(f"Named cloudflared tunnel exited early with code {cf_proc.returncode}")
    PUBLIC_URL = CF_STATIC_URL
else:
    pattern = re.compile(r"https://[a-z0-9-]+\\.trycloudflare\\.com")
    max_attempts = 4
    for attempt in range(1, max_attempts + 1):
        subprocess.run(["pkill", "-f", "cloudflared"], stderr=subprocess.DEVNULL)
        time.sleep(1)
        cf_proc = subprocess.Popen(
            [str(CLOUDFLARED_BIN), "tunnel", "--no-autoupdate", "--url", f"http://{PROXY_HOST}:{PROXY_PORT}"],
            stdout=cf_log_path.open("w", encoding="utf-8"),
            stderr=subprocess.STDOUT,
        )
        for _ in range(30):
            if cf_proc.poll() is not None:
                break
            txt = cf_log_path.read_text(encoding="utf-8", errors="ignore")
            m = pattern.search(txt)
            if m:
                PUBLIC_URL = m.group(0)
                break
            time.sleep(1)
        if PUBLIC_URL:
            break
        tail = cf_log_path.read_text(encoding="utf-8", errors="ignore")[-600:]
        print(f"cloudflared attempt {attempt}/{max_attempts} failed: {tail.strip()}")
        if attempt < max_attempts:
            backoff = attempt * 4
            print(f"Retrying cloudflared quick tunnel in {backoff}s ...")
            time.sleep(backoff)

if not PUBLIC_URL:
    print(cf_log_path.read_text(encoding="utf-8", errors="ignore")[-2000:])
    raise TimeoutError(
        "Failed to extract Cloudflare tunnel URL after retries (trycloudflare.com 429 rate-limit). "
        "Wait ~30s and retry, or set CLOUDFLARE_TUNNEL_TOKEN + CLOUDFLARE_TUNNEL_URL."
    )

print("\\n" + "=" * 78)
print("COPY THESE LINES INTO YOUR LOCAL .env FILE")
print("=" * 78)
print(f"COLAB_PROFILE={PROFILE}")
print(f"COLAB_API_BASE_URL={PUBLIC_URL}")
print(f"COLAB_API_KEY={API_KEY}")
print(f"COLAB_SERVED_MODEL={SERVED_MODEL}")
print(f"COLAB_IDLE_TIMEOUT_MINUTES={IDLE_TIMEOUT_MINUTES}")
print("=" * 78)
"""
        ),
        code_cell(
            """
#@title 6. Live Health & Proxy Log Monitor (Keep Running While Working)
import time
import urllib.request

print(f"Monitoring endpoint: {PUBLIC_URL}")
print("Stop this cell only when you want to shut down monitoring (servers stay alive until runtime stops).")
last_proxy_pos = 0
while True:
    if backend_proc.poll() is not None:
        print("ERROR: Backend exited! Tail of backend.log:")
        print(backend_log_path.read_text(encoding="utf-8", errors="ignore")[-3000:])
        break
    if proxy_proc.poll() is not None:
        tail = proxy_log_path.read_text(encoding="utf-8", errors="ignore")[-2000:]
        if "Idle auto-shutdown" in tail:
            print("Idle auto-shutdown triggered — stopping backend, tunnel, and releasing Colab GPU runtime ...")
            for p in (backend_proc, cf_proc):
                try:
                    p.terminate()
                except Exception:
                    pass
            try:
                from google.colab import runtime
                runtime.unassign()
            except Exception as exc:
                print(f"Note: could not auto-unassign Colab runtime ({exc}); stop runtime manually if needed.")
        else:
            print("ERROR: Proxy exited! Tail of proxy.log:")
            print(tail)
        break
    if cf_proc.poll() is not None:
        print("ERROR: cloudflared exited! Tail of cloudflared.log:")
        print(cf_log_path.read_text(encoding="utf-8", errors="ignore")[-2000:])
        break

    proxy_text = proxy_log_path.read_text(encoding="utf-8", errors="ignore")
    if len(proxy_text) > last_proxy_pos:
        print(proxy_text[last_proxy_pos:], end="", flush=True)
        last_proxy_pos = len(proxy_text)
    time.sleep(3)
"""
        ),
    ]

    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "colab": {
                "provenance": [],
                "gpuType": "L4",
                "machine_shape": "hm",
            },
            "kernelspec": {
                "name": "python3",
                "display_name": "Python 3",
            },
            "language_info": {
                "name": "python",
            },
            "accelerator": "GPU",
        },
        "cells": cells,
    }


def main() -> int:
    nb = build_notebook()
    OUTPUT_NOTEBOOK.write_text(json.dumps(nb, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Generated {OUTPUT_NOTEBOOK} ({OUTPUT_NOTEBOOK.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
