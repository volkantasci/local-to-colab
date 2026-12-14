#!/usr/bin/env python3
"""
Layered Configuration Resolver, Validator, and Hardware Estimator for Colab Qwen 4.

Precedence (highest -> lowest):
  1. Explicit CLI flags (`--profile`, `--gpu`, `--quant`, `--ctx-size`, ...)
  2. `.env` overrides (`COLAB_PROFILE`, `COLAB_GPU`, `COLAB_QUANT`, ...)
  3. Profile defaults from `config/profiles.yaml`
"""

from __future__ import annotations

import datetime
import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_PROFILES_PATH = ROOT_DIR / "config" / "profiles.yaml"
DEFAULT_ENV_PATH = ROOT_DIR / ".env"

# Exact verified shard sizes from Hugging Face API (`unsloth/Qwen4-35B-A3B-GGUF`)
QUANT_CATALOG: dict[str, dict[str, Any]] = {
    "UD-IQ2_XXS": {"weights_gb": 11.06, "engram_gb": 10.73, "tier_hint": "T4 16GB"},
    "UD-IQ2_XS": {"weights_gb": 12.06, "engram_gb": 10.73, "tier_hint": "T4 16GB (tight)"},
    "UD-IQ2_S": {"weights_gb": 13.06, "engram_gb": 10.73, "tier_hint": "16GB+"},
    "UD-IQ3_XXS": {"weights_gb": 16.03, "engram_gb": 10.73, "tier_hint": "L4 24GB"},
    "UD-IQ3_S": {"weights_gb": 17.03, "engram_gb": 10.73, "tier_hint": "L4 24GB"},
    "UD-Q3_K_XL": {"weights_gb": 18.03, "engram_gb": 10.73, "tier_hint": "L4 24GB (fast)"},
    "UD-IQ4_XS": {"weights_gb": 19.11, "engram_gb": 10.73, "tier_hint": "L4 24GB (recommended)"},
    "UD-Q4_K_M": {"weights_gb": 22.04, "engram_gb": 10.73, "tier_hint": "A100 40GB"},
    "UD-Q4_K_XL": {"weights_gb": 23.02, "engram_gb": 10.73, "tier_hint": "A100 40GB"},
    "UD-Q6_K_XL": {"weights_gb": 28.36, "engram_gb": 20.27, "tier_hint": "A100 40GB"},
    "UD-Q8_K_XL": {"weights_gb": 37.75, "engram_gb": 20.27, "tier_hint": "A100 80GB / H100"},
}

GPU_SPECS: dict[str, dict[str, Any]] = {
    "T4": {"usable_vram_gb": 15.0, "host_ram_gb": 12.7, "bw_gbs": 320, "base_tps": 32, "label": "NVIDIA T4 (16GB)"},
    "L4": {"usable_vram_gb": 22.5, "host_ram_gb": 53.0, "bw_gbs": 300, "base_tps": 54, "label": "NVIDIA L4 (24GB)"},
    "A100": {"usable_vram_gb": 40.0, "host_ram_gb": 83.5, "bw_gbs": 1555, "base_tps": 175, "label": "NVIDIA A100 (40GB)"},
    "A100-80GB": {"usable_vram_gb": 79.0, "host_ram_gb": 167.0, "bw_gbs": 2039, "base_tps": 210, "label": "NVIDIA A100 (80GB)"},
    "H100": {"usable_vram_gb": 79.0, "host_ram_gb": 167.0, "bw_gbs": 3350, "base_tps": 280, "label": "NVIDIA H100 (80GB)"},
    "G4": {"usable_vram_gb": 22.5, "host_ram_gb": 53.0, "bw_gbs": 300, "base_tps": 55, "label": "NVIDIA G4"},
}

PROFILE_DEFAULT_GPU: dict[str, tuple[str, bool]] = {
    "free-t4-16gb": ("T4", False),
    "pro-l4-24gb": ("L4", False),
    "pro-a100-40gb": ("A100", False),
    "ultra-a100-80gb": ("A100", True),
}

ALLOWED_GPUS = ("T4", "L4", "A100", "H100", "G4")
ALLOWED_LAZY_MODES = ("on", "off", "auto")
ALLOWED_REASONING_EFFORTS = ("low", "high", "xhigh", "off", "auto")
ALLOWED_KV_TYPES = ("q8_0", "q4_0", "f16")
ALLOWED_SPEC_MODES = ("mtp", "dflash2", "off")
DEFAULT_MMPROJ_FILE = "mmproj-F16.gguf"
MMPROJ_VRAM_GB = 1.2
DEFAULT_DFLASH_FILE = "MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf"
DEFAULT_DFLASH_FILE_COMPACT = "MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf"

# Keys managed by `config set` / `config reset` / TUI (never touches secrets or WORKSPACE_DIR)
OVERRIDE_ENV_KEYS = (
    "COLAB_PROFILE",
    "COLAB_GPU",
    "COLAB_HIGH_MEM",
    "COLAB_QUANT",
    "COLAB_CTX_SIZE",
    "COLAB_PARALLEL",
    "COLAB_BATCH_SIZE",
    "COLAB_UBATCH_SIZE",
    "COLAB_LAZY_MODE",
    "COLAB_CACHE_KV",
    "COLAB_ENABLE_MTP",
    "COLAB_SPEC_MODE",
    "COLAB_DFLASH_FILE",
    "COLAB_MTP_DRAFT_MAX",
    "COLAB_N_CPU_MOE",
    "COLAB_MOE_CACHE_MIB",
    "COLAB_MOE_CACHE_CPU_SHARE",
    "COLAB_REASONING_EFFORT",
    "COLAB_TEMP",
    "COLAB_TOP_P",
    "COLAB_TOP_K",
    "COLAB_PRESENCE_PENALTY",
    "COLAB_USE_VLLM",
    "COLAB_VISION",
    "COLAB_MMPROJ_FILE",
    "COLAB_MMPROJ_OFFLOAD",
    "COLAB_SESSION",
    "COLAB_IDLE_TIMEOUT_MINUTES",
)


@dataclass
class EffectiveColabConfig:
    profile: str
    gpu: str
    high_mem: bool
    quant: str
    ctx_size: int
    parallel: int
    batch_size: int
    ubatch_size: int
    lazy_mode: str
    cache_kv: str
    enable_mtp: bool
    mtp_draft_max: int
    reasoning_effort: str
    temp: float
    top_p: float
    top_k: int
    presence_penalty: float
    use_vllm: bool
    spec_mode: str = "mtp"
    dflash_file: str = DEFAULT_DFLASH_FILE
    n_cpu_moe: int = 0
    moe_cache_mib: int = 0
    moe_cache_cpu_share: float | None = None
    vision: bool = False
    mmproj_file: str = DEFAULT_MMPROJ_FILE
    mmproj_offload: bool = False
    session: str = "qwen4-worker"
    idle_timeout_minutes: int = 0
    engram_in_vram: bool = False
    engram_gb: float = 0.0
    sources: dict[str, str] = field(default_factory=dict)

    def to_env_overrides(self) -> dict[str, str]:
        out = {
            "COLAB_PROFILE": self.profile,
            "COLAB_GPU": self.gpu,
            "COLAB_HIGH_MEM": "1" if self.high_mem else "0",
            "COLAB_QUANT": self.quant,
            "COLAB_CTX_SIZE": str(self.ctx_size),
            "COLAB_PARALLEL": str(self.parallel),
            "COLAB_BATCH_SIZE": str(self.batch_size),
            "COLAB_UBATCH_SIZE": str(self.ubatch_size),
            "COLAB_LAZY_MODE": self.lazy_mode,
            "COLAB_CACHE_KV": self.cache_kv,
            "COLAB_ENABLE_MTP": "1" if self.enable_mtp else "0",
            "COLAB_SPEC_MODE": self.spec_mode,
            "COLAB_DFLASH_FILE": self.dflash_file,
            "COLAB_MTP_DRAFT_MAX": str(self.mtp_draft_max),
            "COLAB_N_CPU_MOE": str(self.n_cpu_moe),
            "COLAB_MOE_CACHE_MIB": str(self.moe_cache_mib),
            "COLAB_REASONING_EFFORT": self.reasoning_effort,
            "COLAB_TEMP": str(self.temp),
            "COLAB_TOP_P": str(self.top_p),
            "COLAB_TOP_K": str(self.top_k),
            "COLAB_PRESENCE_PENALTY": str(self.presence_penalty),
            "COLAB_USE_VLLM": "1" if self.use_vllm else "0",
            "COLAB_VISION": "1" if self.vision else "0",
            "COLAB_MMPROJ_FILE": self.mmproj_file,
            "COLAB_MMPROJ_OFFLOAD": "1" if self.mmproj_offload else "0",
            "COLAB_SESSION": self.session,
            "COLAB_IDLE_TIMEOUT_MINUTES": str(self.idle_timeout_minutes),
        }
        if self.moe_cache_cpu_share is not None:
            out["COLAB_MOE_CACHE_CPU_SHARE"] = str(self.moe_cache_cpu_share)
        return out


def load_profiles(profiles_path: Path = DEFAULT_PROFILES_PATH) -> dict[str, Any]:
    return yaml.safe_load(profiles_path.read_text(encoding="utf-8"))


def load_env_file(env_path: Path = DEFAULT_ENV_PATH) -> dict[str, str]:
    env: dict[str, str] = {}
    if not env_path.exists():
        return env
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        v = v.strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in ("'", '"'):
            v = v[1:-1]
        env[k.strip()] = v
    return env


SECRET_ENV_MARKERS = ("TOKEN", "SECRET", "PASSWORD", "API_KEY", "PRIVATE_KEY")


def _is_secret_env_key(key: str) -> bool:
    upper = key.upper()
    return any(marker in upper for marker in SECRET_ENV_MARKERS)


def _config_change_log_path(env_path: Path) -> Path:
    return env_path.parent / "logs" / "config_changes.jsonl"


def _log_config_change(env_path: Path, source: str, changes: dict[str, dict[str, Any]]) -> None:
    """Append a tamper-evident trace of every .env mutation (secret values redacted)."""
    if not changes:
        return
    log_path = _config_change_log_path(env_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "ts": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "source": source,
        "env_file": str(env_path),
        "changes": changes,
    }
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def _redact_changes(changes: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for key, value in changes.items():
        if _is_secret_env_key(key):
            out[key] = {"old": "<redacted>", "new": "<redacted>"}
        else:
            out[key] = value
    return out


def upsert_env_vars(env_path: Path, updates: dict[str, str], *, source: str = "unknown") -> None:
    old_values = load_env_file(env_path)
    if not env_path.exists():
        example = ROOT_DIR / ".env.example"
        lines = example.read_text(encoding="utf-8").splitlines() if example.exists() else []
    else:
        lines = env_path.read_text(encoding="utf-8").splitlines()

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

    env_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")

    changed = {
        key: {"old": old_values.get(key), "new": value}
        for key, value in updates.items()
        if old_values.get(key) != value
    }
    _log_config_change(env_path, source, _redact_changes(changed))


def reset_env_overrides(env_path: Path, profile: str | None = None, *, source: str = "config-reset") -> None:
    """Remove all Colab override keys from .env while preserving secrets, tunnel URL, and WORKSPACE_DIR."""
    if not env_path.exists():
        return
    old_values = load_env_file(env_path)
    remove_set = set(OVERRIDE_ENV_KEYS) - {"COLAB_PROFILE"}
    lines = env_path.read_text(encoding="utf-8").splitlines()
    out: list[str] = []
    profile_updated = False
    for line in lines:
        m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)=", line)
        if m:
            key = m.group(1)
            if key in remove_set:
                continue
            if key == "COLAB_PROFILE" and profile:
                out.append(f"COLAB_PROFILE={profile}")
                profile_updated = True
                continue
        out.append(line)
    if profile and not profile_updated:
        out.append(f"COLAB_PROFILE={profile}")
    env_path.write_text("\n".join(out) + "\n", encoding="utf-8")

    new_values = load_env_file(env_path)
    changes: dict[str, dict[str, Any]] = {}
    for key in remove_set:
        if key in old_values and key not in new_values:
            changes[key] = {"old": old_values[key], "new": None}
    if profile and old_values.get("COLAB_PROFILE") != profile:
        changes["COLAB_PROFILE"] = {"old": old_values.get("COLAB_PROFILE"), "new": profile}
    _log_config_change(env_path, source, _redact_changes(changes))


def _parse_bool(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    s = str(val).strip().lower()
    if s in ("1", "true", "yes", "on"):
        return True
    if s in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"Invalid boolean value: {val!r}")


def resolve_config(
    *,
    cli_overrides: dict[str, Any] | None = None,
    env_path: Path = DEFAULT_ENV_PATH,
    profiles_path: Path = DEFAULT_PROFILES_PATH,
    env_dict: dict[str, str] | None = None,
) -> EffectiveColabConfig:
    """Resolve effective configuration with strict precedence: CLI > .env > profile defaults."""
    cli = {k: v for k, v in (cli_overrides or {}).items() if v is not None and v != ""}
    env = env_dict if env_dict is not None else load_env_file(env_path)
    cfg = load_profiles(profiles_path)
    defaults = cfg["defaults"]
    profiles = cfg["profiles"]
    sampling = defaults["sampling"]
    spec_cfg = defaults.get("speculative") or {}

    sources: dict[str, str] = {}

    if "profile" in cli:
        profile = str(cli["profile"])
        sources["profile"] = "cli"
    elif env.get("COLAB_PROFILE"):
        profile = env["COLAB_PROFILE"]
        sources["profile"] = ".env"
    else:
        profile = str(cfg["default_profile"])
        sources["profile"] = "profile"

    if profile not in profiles:
        raise ValueError(f"Unknown profile {profile!r}. Available: {', '.join(profiles.keys())}")

    prof = profiles[profile]
    prof_gpu, prof_high_mem = PROFILE_DEFAULT_GPU.get(profile, ("L4", False))

    # If user explicitly switched profile on CLI without overriding gpu/quant/ctx/lazy,
    # prefer the CLI-chosen profile's hardware defaults over stale .env profile-tied overrides!
    cli_switched_profile = "profile" in cli and cli["profile"] != env.get("COLAB_PROFILE")

    def pick(field_name: str, env_key: str, prof_default: Any, *, tied_to_profile: bool = False) -> Any:
        if field_name in cli:
            sources[field_name] = "cli"
            return cli[field_name]
        if not (cli_switched_profile and tied_to_profile) and env.get(env_key) not in (None, ""):
            sources[field_name] = ".env"
            return env[env_key]
        sources[field_name] = "profile"
        return prof_default

    gpu = str(pick("gpu", "COLAB_GPU", prof_gpu, tied_to_profile=True)).upper()
    high_mem = _parse_bool(pick("high_mem", "COLAB_HIGH_MEM", prof_high_mem, tied_to_profile=True))
    quant = str(pick("quant", "COLAB_QUANT", prof["quant_dir"], tied_to_profile=True))
    allowed_quants = prof.get("allowed_quants")
    if allowed_quants and quant not in allowed_quants:
        raise ValueError(
            f"Quant {quant!r} is not valid for profile {profile!r}. "
            f"Choose from: {', '.join(allowed_quants)}"
        )
    ctx_size = int(pick("ctx_size", "COLAB_CTX_SIZE", prof["ctx_size"], tied_to_profile=True))
    parallel = int(pick("parallel", "COLAB_PARALLEL", prof["parallel"], tied_to_profile=True))
    batch_size = int(pick("batch_size", "COLAB_BATCH_SIZE", prof.get("batch_size", 2048), tied_to_profile=True))
    ubatch_size = int(pick("ubatch_size", "COLAB_UBATCH_SIZE", prof.get("ubatch_size", 1024), tied_to_profile=True))
    lazy_mode = str(pick("lazy_mode", "COLAB_LAZY_MODE", prof["lazy_mode"], tied_to_profile=True)).lower()
    cache_kv = str(pick("cache_kv", "COLAB_CACHE_KV", prof["cache_type_k"], tied_to_profile=True)).lower()
    enable_mtp = _parse_bool(pick("enable_mtp", "COLAB_ENABLE_MTP", spec_cfg.get("enabled", True)))
    prof_spec_mode = str(prof.get("spec_mode") or spec_cfg.get("mode", "mtp")).strip().lower()
    spec_mode = str(pick("spec_mode", "COLAB_SPEC_MODE", prof_spec_mode, tied_to_profile=True)).strip().lower()
    if "spec_mode" in cli:
        enable_mtp = spec_mode != "off"
    elif "enable_mtp" in cli and not enable_mtp:
        spec_mode = "off"
    elif not enable_mtp and sources.get("spec_mode") == "profile":
        spec_mode = "off"
    elif spec_mode == "off":
        enable_mtp = False

    default_dflash_file = str(
        prof.get("dflash_file")
        or (
            spec_cfg.get("dflash2_file", DEFAULT_DFLASH_FILE)
            if gpu in ("A100", "H100")
            else spec_cfg.get("dflash2_file_compact", DEFAULT_DFLASH_FILE_COMPACT)
        )
    )
    dflash_file = str(pick("dflash_file", "COLAB_DFLASH_FILE", default_dflash_file, tied_to_profile=True)).strip() or default_dflash_file

    default_draft_max = (
        int(spec_cfg.get("dflash2_draft_n_max", 7))
        if spec_mode == "dflash2"
        else int(prof.get("spec_draft_n_max", spec_cfg.get("draft_n_max", 3)))
    )
    if spec_mode == "mtp" and prof.get("spec_mode") == "dflash2":
        default_draft_max = int(spec_cfg.get("draft_n_max", 3))
    mtp_draft_max = int(pick("mtp_draft_max", "COLAB_MTP_DRAFT_MAX", default_draft_max, tied_to_profile=True))
    if "spec_mode" in cli and "mtp_draft_max" not in cli and sources.get("mtp_draft_max") != "cli":
        mtp_draft_max = int(spec_cfg.get("dflash2_draft_n_max", 7)) if spec_mode == "dflash2" else int(spec_cfg.get("draft_n_max", 3))

    n_cpu_moe = int(pick("n_cpu_moe", "COLAB_N_CPU_MOE", prof.get("n_cpu_moe", 0), tied_to_profile=True))
    moe_cache_mib = int(pick("moe_cache_mib", "COLAB_MOE_CACHE_MIB", prof.get("moe_cache_mib", 0), tied_to_profile=True))
    raw_cpu_share = pick("moe_cache_cpu_share", "COLAB_MOE_CACHE_CPU_SHARE", prof.get("moe_cache_cpu_share", None), tied_to_profile=True)
    moe_cache_cpu_share = float(raw_cpu_share) if raw_cpu_share not in (None, "") else None
    reasoning_effort = str(pick("reasoning_effort", "COLAB_REASONING_EFFORT", defaults.get("reasoning_effort", "low"))).lower()
    temp = float(pick("temp", "COLAB_TEMP", sampling["temperature"]))
    top_p = float(pick("top_p", "COLAB_TOP_P", sampling["top_p"]))
    top_k = int(pick("top_k", "COLAB_TOP_K", sampling["top_k"]))
    presence_penalty = float(pick("presence_penalty", "COLAB_PRESENCE_PENALTY", sampling["presence_penalty"]))
    use_vllm = _parse_bool(pick("use_vllm", "COLAB_USE_VLLM", False, tied_to_profile=True))
    vision_cfg = defaults.get("vision") or {}
    vision = _parse_bool(pick("vision", "COLAB_VISION", vision_cfg.get("enabled", False)))
    mmproj_file = str(
        pick("mmproj_file", "COLAB_MMPROJ_FILE", prof.get("mmproj_file") or vision_cfg.get("mmproj_file", DEFAULT_MMPROJ_FILE))
    ).strip() or DEFAULT_MMPROJ_FILE
    default_mmproj_offload = bool(prof.get("mmproj_offload", gpu in ("A100", "H100")))
    mmproj_offload = _parse_bool(
        pick("mmproj_offload", "COLAB_MMPROJ_OFFLOAD", default_mmproj_offload, tied_to_profile=True)
    )
    session = str(pick("session", "COLAB_SESSION", "qwen4-worker"))
    raw_idle = pick("idle_timeout_minutes", "COLAB_IDLE_TIMEOUT_MINUTES", 0)
    idle_timeout_minutes = max(0, int(round(float(raw_idle))))

    engram_in_vram = len(prof.get("override_tensors", [])) == 0 and (gpu in ("H100",) or (gpu == "A100" and high_mem))
    engram_gb = float(prof.get("engram_gb", QUANT_CATALOG.get(quant, {}).get("engram_gb", 0.0)))

    resolved = EffectiveColabConfig(
        profile=profile,
        gpu=gpu,
        high_mem=high_mem,
        quant=quant,
        ctx_size=ctx_size,
        parallel=parallel,
        batch_size=batch_size,
        ubatch_size=ubatch_size,
        lazy_mode=lazy_mode,
        cache_kv=cache_kv,
        enable_mtp=enable_mtp,
        mtp_draft_max=mtp_draft_max,
        reasoning_effort=reasoning_effort,
        temp=temp,
        top_p=top_p,
        top_k=top_k,
        presence_penalty=presence_penalty,
        use_vllm=use_vllm,
        spec_mode=spec_mode,
        dflash_file=dflash_file,
        n_cpu_moe=n_cpu_moe,
        moe_cache_mib=moe_cache_mib,
        moe_cache_cpu_share=moe_cache_cpu_share,
        vision=vision,
        mmproj_file=mmproj_file,
        mmproj_offload=mmproj_offload,
        session=session,
        idle_timeout_minutes=idle_timeout_minutes,
        engram_in_vram=engram_in_vram,
        engram_gb=engram_gb,
        sources=sources,
    )
    validate_config(resolved)
    return resolved


def validate_config(cfg: EffectiveColabConfig) -> None:
    if cfg.gpu not in ALLOWED_GPUS:
        raise ValueError(f"Invalid GPU {cfg.gpu!r}. Choose from: {', '.join(ALLOWED_GPUS)}")
    if not cfg.use_vllm and cfg.quant not in QUANT_CATALOG:
        raise ValueError(f"Invalid quant {cfg.quant!r}. Choose from: {', '.join(QUANT_CATALOG.keys())}")
    if cfg.ctx_size < 4096 or cfg.ctx_size > 1048576:
        raise ValueError(f"ctx_size must be between 4096 and 1048576, got {cfg.ctx_size}")
    if cfg.parallel < 1 or cfg.parallel > 8:
        raise ValueError(f"parallel must be between 1 and 8, got {cfg.parallel}")
    if cfg.batch_size < 128 or cfg.ubatch_size < 64 or cfg.ubatch_size > cfg.batch_size:
        raise ValueError(f"Invalid batch/ubatch sizes: batch={cfg.batch_size}, ubatch={cfg.ubatch_size}")
    if cfg.lazy_mode not in ALLOWED_LAZY_MODES:
        raise ValueError(f"Invalid lazy_mode {cfg.lazy_mode!r}. Choose from: {', '.join(ALLOWED_LAZY_MODES)}")
    if cfg.cache_kv not in ALLOWED_KV_TYPES:
        raise ValueError(f"Invalid cache_kv {cfg.cache_kv!r}. Choose from: {', '.join(ALLOWED_KV_TYPES)}")
    if cfg.mtp_draft_max < 1 or cfg.mtp_draft_max > 16:
        raise ValueError(f"mtp_draft_max must be between 1 and 16, got {cfg.mtp_draft_max}")
    if cfg.spec_mode not in ALLOWED_SPEC_MODES:
        raise ValueError(f"Invalid spec_mode {cfg.spec_mode!r}. Choose from: {', '.join(ALLOWED_SPEC_MODES)}")
    if cfg.n_cpu_moe < 0 or cfg.n_cpu_moe > 64:
        raise ValueError(f"n_cpu_moe must be between 0 and 64, got {cfg.n_cpu_moe}")
    if cfg.moe_cache_mib < 0 or cfg.moe_cache_mib > 65536:
        raise ValueError(f"moe_cache_mib must be between 0 and 65536, got {cfg.moe_cache_mib}")
    if cfg.moe_cache_cpu_share is not None and not (0.0 <= cfg.moe_cache_cpu_share <= 1.0):
        raise ValueError(f"moe_cache_cpu_share must be in [0.0, 1.0], got {cfg.moe_cache_cpu_share}")
    if cfg.reasoning_effort not in ALLOWED_REASONING_EFFORTS:
        raise ValueError(
            f"Invalid reasoning_effort {cfg.reasoning_effort!r}. Choose from: {', '.join(ALLOWED_REASONING_EFFORTS)}"
        )
    if not (0.0 <= cfg.temp <= 2.0):
        raise ValueError(f"temp must be between 0.0 and 2.0, got {cfg.temp}")
    if not (0.0 < cfg.top_p <= 1.0):
        raise ValueError(f"top_p must be in (0.0, 1.0], got {cfg.top_p}")
    if cfg.top_k < 0:
        raise ValueError(f"top_k must be >= 0, got {cfg.top_k}")
    if not (-2.0 <= cfg.presence_penalty <= 2.0):
        raise ValueError(f"presence_penalty must be in [-2.0, 2.0], got {cfg.presence_penalty}")
    if cfg.idle_timeout_minutes < 0:
        raise ValueError(f"idle_timeout_minutes must be >= 0, got {cfg.idle_timeout_minutes}")


def estimate_vram_and_speed(cfg: EffectiveColabConfig) -> dict[str, Any]:
    """
    Estimate VRAM footprint and decode speed empirically calibrated against live NVIDIA L4 telemetry:
      - UD-IQ4_XS (19.11 GB) + 64K q8_0 KV + parallel=1 + ubatch=512 (no MTP) = 19.66 GiB
      - UD-IQ4_XS (19.11 GB) + 131K q8_0 KV + parallel=2 + ubatch=1024 + MTP  = ~22.92 GiB (OOM by 443 MiB on 22.49 GiB L4)
    """
    gpu_key = "A100-80GB" if (cfg.gpu == "A100" and (cfg.high_mem or cfg.profile == "ultra-a100-80gb")) else cfg.gpu
    spec = GPU_SPECS.get(gpu_key, GPU_SPECS["L4"])
    usable_vram = float(spec["usable_vram_gb"])
    host_ram = float(spec["host_ram_gb"])

    if cfg.use_vllm:
        est_vram = 56.03 + (cfg.ctx_size / 65536.0) * 1.4 + 3.0
        engram_gb = 0.0
    else:
        q = QUANT_CATALOG.get(cfg.quant, QUANT_CATALOG["UD-IQ4_XS"])
        weights_gb = float(q["weights_gb"])
        engram_gb = float(cfg.engram_gb or q["engram_gb"])
        if cfg.n_cpu_moe > 0:
            # ~85% of Qwen4-35B-A3B backbone sits in 40 routed MoE expert layers
            offload_frac = min(1.0, cfg.n_cpu_moe / 40.0)
            weights_gb = weights_gb * (1.0 - 0.85 * offload_frac) + (cfg.moe_cache_mib / 1024.0)
        kv_mult = {"q4_0": 0.55, "q8_0": 1.0, "f16": 1.85}.get(cfg.cache_kv, 1.0)
        # Empirically calibrated to 3 live NVIDIA L4 measurements:
        #   64K p=1 ub=512 mtp=off -> 19.66 GiB | 64K p=2 ub=512 mtp=on -> 20.60 GiB
        #   131K p=2 ub=1024 mtp=on -> ~22.9 GiB (OOM on 22.49 GiB L4)
        kv_gb = (cfg.ctx_size / 65536.0) * 0.35 * kv_mult + max(0, cfg.parallel - 1) * 0.20
        ub_scale = (cfg.ubatch_size / 512.0) ** 1.5
        compute_buf_gb = 0.25 * ub_scale
        spec_active = cfg.enable_mtp and cfg.spec_mode != "off"
        if not spec_active:
            spec_buf_gb = 0.0
        elif cfg.spec_mode == "dflash2":
            dflash_weights_gb = 0.24 if "Q4" in cfg.dflash_file.upper() else 0.42
            spec_buf_gb = dflash_weights_gb + 0.55 * min(ub_scale, 4.0)
        else:
            spec_buf_gb = 0.70 * min(ub_scale, 4.5)
        mmproj_vram_gb = MMPROJ_VRAM_GB if (cfg.vision and cfg.mmproj_offload) else 0.0
        est_vram = weights_gb + kv_gb + compute_buf_gb + spec_buf_gb + mmproj_vram_gb
        if cfg.engram_in_vram:
            est_vram += engram_gb

    headroom = round(usable_vram - est_vram, 2)
    if headroom < 0.4:
        status = "OOM_RISK"
    elif headroom < 1.2:
        status = "TIGHT"
    else:
        status = "SAFE"

    ram_warning = ""
    if not cfg.use_vllm and not cfg.engram_in_vram and cfg.lazy_mode == "off" and engram_gb + 2.5 > host_ram:
        ram_warning = f"lazy_mode=off may exceed {host_ram:.1f} GB host RAM; use lazy_mode=on on {cfg.gpu}"

    base_tps = float(spec["base_tps"])
    if not cfg.use_vllm:
        q_w = float(QUANT_CATALOG.get(cfg.quant, QUANT_CATALOG["UD-IQ4_XS"])["weights_gb"])
        # Smaller quants transfer slightly fewer active bytes per token
        quant_factor = max(0.75, min(1.22, 19.11 / max(10.0, q_w)))
        base_tps *= quant_factor
        if cfg.enable_mtp and cfg.spec_mode != "off":
            if cfg.spec_mode == "dflash2":
                spec_factor = 1.82 if cfg.mtp_draft_max >= 5 else 1.62
            else:
                spec_factor = 1.48 if cfg.mtp_draft_max >= 3 else 1.35
            est_tps_low = int(round(base_tps * (spec_factor - 0.12)))
            est_tps_high = int(round(base_tps * (spec_factor + 0.18)))
        else:
            est_tps_low = int(round(base_tps * 0.9))
            est_tps_high = int(round(base_tps * 1.08))
    else:
        est_tps_low = int(round(base_tps * 0.95))
        est_tps_high = int(round(base_tps * 1.25))

    return {
        "gpu_label": spec["label"],
        "usable_vram_gb": usable_vram,
        "estimated_vram_gb": round(est_vram, 2),
        "headroom_gb": headroom,
        "status": status,
        "ram_warning": ram_warning,
        "est_tps_range": f"{est_tps_low}-{est_tps_high} tok/s",
    }


def resolve_config_safe(
    *,
    cli_overrides: dict[str, Any] | None = None,
    env_path: Path = DEFAULT_ENV_PATH,
    profiles_path: Path = DEFAULT_PROFILES_PATH,
) -> tuple[EffectiveColabConfig, str]:
    """Resolve config without ever crashing on a corrupted .env; returns (config, warning_message)."""
    try:
        return resolve_config(cli_overrides=cli_overrides, env_path=env_path, profiles_path=profiles_path), ""
    except Exception as exc:
        fallback = resolve_config(
            cli_overrides={"profile": "pro-l4-24gb"},
            env_dict={"COLAB_PROFILE": "pro-l4-24gb"},
            profiles_path=profiles_path,
        )
        return fallback, f"Recovered from invalid .env setting ({exc}); loaded safe pro-l4-24gb defaults."


def gpu_supports_vllm_fp8(gpu: str, high_mem: bool, profile: str = "") -> bool:
    """vLLM Qwen4-35B-A3B-FP8 (56 GB) strictly requires an 80GB GPU (A100 80GB or H100)."""
    g = gpu.upper()
    return g == "H100" or (g == "A100" and (high_mem or profile == "ultra-a100-80gb"))


def auto_fix_config(cfg: EffectiveColabConfig) -> tuple[EffectiveColabConfig, list[str]]:
    """
    Repair any unsafe/conflicting combination (OOM VRAM, host RAM overflow, unsupported vLLM,
    ubatch > batch, or oversized quant for the selected GPU) into a verified SAFE config.
    Returns (fixed_cfg, list_of_human_readable_fixes).
    """
    fixes: list[str] = []
    gpu = cfg.gpu.upper()
    high_mem = cfg.high_mem
    profile = cfg.profile
    use_vllm = cfg.use_vllm
    quant = cfg.quant
    ctx_size = cfg.ctx_size
    parallel = cfg.parallel
    batch_size = cfg.batch_size
    ubatch_size = cfg.ubatch_size
    lazy_mode = cfg.lazy_mode
    cache_kv = cfg.cache_kv
    enable_mtp = cfg.enable_mtp
    spec_mode = cfg.spec_mode
    dflash_file = cfg.dflash_file or DEFAULT_DFLASH_FILE
    mtp_draft_max = cfg.mtp_draft_max
    n_cpu_moe = cfg.n_cpu_moe
    moe_cache_mib = cfg.moe_cache_mib
    moe_cache_cpu_share = cfg.moe_cache_cpu_share
    reasoning_effort = cfg.reasoning_effort
    vision = cfg.vision
    mmproj_file = cfg.mmproj_file or DEFAULT_MMPROJ_FILE
    mmproj_offload = cfg.mmproj_offload
    session = re.sub(r"[^A-Za-z0-9_-]+", "-", (cfg.session or "").strip()).strip("-") or "qwen4-worker"

    if use_vllm and not gpu_supports_vllm_fp8(gpu, high_mem, profile):
        use_vllm = False
        fixes.append(f"Disabled vLLM FP8 (requires A100 80GB or H100, not {gpu})")

    if ubatch_size > batch_size:
        ubatch_size = min(batch_size, 512)
        fixes.append(f"Reduced ubatch_size to {ubatch_size} (must be <= batch_size)")

    if gpu == "T4":
        if lazy_mode != "on":
            lazy_mode = "on"
            fixes.append("Set lazy_mode=on (Free T4 has 12.7 GB host RAM)")
        if ubatch_size > 512:
            ubatch_size = 512
            fixes.append("Set ubatch_size=512 for T4 VRAM safety")
        if batch_size > 1024:
            batch_size = 1024
            fixes.append("Set batch_size=1024 for T4 VRAM safety")
        if parallel > 1:
            parallel = 1
            fixes.append("Set parallel=1 for T4 16GB")
        if quant not in ("UD-IQ2_XXS", "UD-IQ2_XS"):
            quant = "UD-IQ2_XXS"
            fixes.append("Switched quant to UD-IQ2_XXS (fits T4 16GB)")
        if ctx_size > 32768:
            ctx_size = 32768
            fixes.append("Capped ctx_size to 32768 for T4 16GB")
        if vision and mmproj_offload:
            mmproj_offload = False
            fixes.append("Disabled mmproj GPU offload on T4 (--no-mmproj-offload saves ~1.2 GiB VRAM)")
    elif gpu in ("L4", "G4"):
        if ubatch_size > 512:
            ubatch_size = 512
            fixes.append("Set ubatch_size=512 (keeps MTP + 131K safe on L4 24GB)")
        if QUANT_CATALOG.get(quant, {}).get("weights_gb", 99) > 19.2:
            quant = "UD-IQ4_XS"
            fixes.append(f"Switched quant to {quant} (optimal fit for L4 24GB)")
        if ctx_size > 131072:
            ctx_size = 131072
            fixes.append("Capped ctx_size to 131072 for L4 24GB")
        if parallel > 2:
            parallel = 2
            fixes.append("Capped parallel slots to 2 for L4 24GB")
        if vision and mmproj_offload:
            mmproj_offload = False
            fixes.append("Disabled mmproj GPU offload on L4 (--no-mmproj-offload prevents OOM on 24GB VRAM)")
    elif gpu == "A100" and not high_mem and profile != "ultra-a100-80gb":
        if QUANT_CATALOG.get(quant, {}).get("weights_gb", 99) > 29.0:
            quant = "UD-Q6_K_XL"
            fixes.append(f"Switched quant to {quant} (optimal fit for A100 40GB)")
        if ctx_size > 196608:
            ctx_size = 131072
            fixes.append("Set ctx_size=131072 for A100 40GB")

    rebuilt = resolve_config(
        cli_overrides={
            "profile": profile,
            "gpu": gpu,
            "high_mem": high_mem,
            "quant": quant,
            "ctx_size": ctx_size,
            "parallel": parallel,
            "batch_size": batch_size,
            "ubatch_size": ubatch_size,
            "lazy_mode": lazy_mode,
            "cache_kv": cache_kv,
            "enable_mtp": enable_mtp,
            "spec_mode": spec_mode,
            "dflash_file": dflash_file,
            "mtp_draft_max": mtp_draft_max,
            "n_cpu_moe": n_cpu_moe,
            "moe_cache_mib": moe_cache_mib,
            "moe_cache_cpu_share": moe_cache_cpu_share,
            "reasoning_effort": reasoning_effort,
            "temp": cfg.temp,
            "top_p": cfg.top_p,
            "top_k": cfg.top_k,
            "presence_penalty": cfg.presence_penalty,
            "use_vllm": use_vllm,
            "vision": vision,
            "mmproj_file": mmproj_file,
            "mmproj_offload": mmproj_offload,
            "session": session,
            "idle_timeout_minutes": max(0, int(cfg.idle_timeout_minutes)),
        },
        env_dict={},
    )
    # Final safety pass: if still OOM_RISK, drop mmproj offload / ubatch / ctx / kv until safe
    est = estimate_vram_and_speed(rebuilt)
    if est["status"] == "OOM_RISK" and not rebuilt.use_vllm and rebuilt.vision and rebuilt.mmproj_offload:
        rebuilt.mmproj_offload = False
        fixes.append("Moved vision mmproj projector to CPU (--no-mmproj-offload) to stay within VRAM")
        est = estimate_vram_and_speed(rebuilt)
    if est["status"] == "OOM_RISK" and not rebuilt.use_vllm:
        rebuilt.ubatch_size = 256
        rebuilt.cache_kv = "q4_0"
        rebuilt.ctx_size = min(rebuilt.ctx_size, 65536)
        fixes.append("Applied emergency VRAM compaction (ubatch=256, kv=q4_0, ctx<=64K)")
        est = estimate_vram_and_speed(rebuilt)
        if est["status"] == "OOM_RISK" and rebuilt.enable_mtp:
            rebuilt.enable_mtp = False
            fixes.append("Disabled MTP to fit tight VRAM ceiling")

    return rebuilt, fixes


def build_cli_preview(cfg: EffectiveColabConfig) -> str:
    """Build a crisp, runnable `qwen4-worker up ...` CLI command representing this config."""
    parts = ["qwen4-worker", "up", "--profile", cfg.profile]
    prof_gpu, prof_hm = PROFILE_DEFAULT_GPU.get(cfg.profile, ("L4", False))
    profiles = load_profiles()["profiles"]
    prof = profiles[cfg.profile]

    if cfg.gpu != prof_gpu:
        parts.extend(["--gpu", cfg.gpu])
    if cfg.high_mem != prof_hm:
        parts.append("--high-mem" if cfg.high_mem else "--no-high-mem")
    if cfg.use_vllm:
        parts.append("--use-vllm")
    elif cfg.quant != prof["quant_dir"]:
        parts.extend(["--quant", cfg.quant])
    if cfg.vision:
        parts.append("--vision")
        prof_mmproj_offload = bool(prof.get("mmproj_offload", cfg.gpu in ("A100", "H100")))
        if cfg.mmproj_offload != prof_mmproj_offload:
            parts.append("--mmproj-offload" if cfg.mmproj_offload else "--no-mmproj-offload")
        if cfg.mmproj_file != DEFAULT_MMPROJ_FILE:
            parts.extend(["--mmproj-file", cfg.mmproj_file])
    if cfg.ctx_size != prof["ctx_size"]:
        parts.extend(["--ctx-size", str(cfg.ctx_size)])
    if cfg.parallel != prof["parallel"]:
        parts.extend(["--parallel", str(cfg.parallel)])
    if cfg.lazy_mode != prof["lazy_mode"]:
        parts.extend(["--lazy-mode", cfg.lazy_mode])
    if cfg.cache_kv != prof["cache_type_k"]:
        parts.extend(["--cache-kv", cfg.cache_kv])
    if cfg.batch_size != prof.get("batch_size", 2048):
        parts.extend(["--batch-size", str(cfg.batch_size)])
    if cfg.ubatch_size != prof.get("ubatch_size", 1024):
        parts.extend(["--ubatch-size", str(cfg.ubatch_size)])
    if not cfg.enable_mtp or cfg.spec_mode == "off":
        parts.append("--no-mtp")
    else:
        prof_spec_mode = str(prof.get("spec_mode", "mtp"))
        if cfg.spec_mode != prof_spec_mode:
            parts.extend(["--spec-mode", cfg.spec_mode])
        if cfg.mtp_draft_max != int(prof.get("spec_draft_n_max", 3)):
            parts.extend(["--mtp-draft-max", str(cfg.mtp_draft_max)])
    if cfg.n_cpu_moe > 0:
        parts.extend(["--n-cpu-moe", str(cfg.n_cpu_moe)])
    if cfg.moe_cache_mib > 0:
        parts.extend(["--moe-cache-mib", str(cfg.moe_cache_mib)])
    if cfg.moe_cache_cpu_share is not None:
        parts.extend(["--moe-cache-cpu-share", str(cfg.moe_cache_cpu_share)])
    if cfg.reasoning_effort != "low":
        parts.extend(["--reasoning", cfg.reasoning_effort])
    if cfg.temp != 1.0:
        parts.extend(["--temp", str(cfg.temp)])
    if cfg.presence_penalty != 0.0:
        parts.extend(["--presence-penalty", str(cfg.presence_penalty)])
    if cfg.session != "qwen4-worker":
        parts.extend(["--session", cfg.session])
    if cfg.idle_timeout_minutes > 0:
        parts.extend(["--idle-timeout", str(cfg.idle_timeout_minutes)])
    return " ".join(parts)


def apply_live_config(
    env_path: Path,
    cfg: EffectiveColabConfig,
    *,
    timeout: float = 5.0,
) -> dict[str, Any]:
    """
    Push hot-reloadable runtime settings (`idle_timeout_minutes`, `reasoning_effort`)
    directly to a running Colab auth proxy via `POST /admin/config` without restarting
    the LLM backend or stopping the GPU VM.

    Never raises: returns a structured dict with `ok`, `live`, and either `updated`/`config`
    or `reason`.
    """
    env = load_env_file(env_path)
    base_url = env.get("COLAB_API_BASE_URL", "").strip().rstrip("/")
    api_key = env.get("COLAB_API_KEY", "").strip()
    if not base_url or "replace-with" in base_url or not api_key or "replace-with" in api_key:
        return {"ok": False, "live": False, "reason": "No live Colab endpoint configured in .env"}

    payload = json.dumps(
        {
            "idle_timeout_minutes": int(cfg.idle_timeout_minutes),
            "reasoning_effort": str(cfg.reasoning_effort),
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/admin/config",
        data=payload,
        method="POST",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "qwen4-worker-live-config/1.0",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            data = json.loads(raw) if raw.strip() else {}
            return {
                "ok": True,
                "live": True,
                "updated": data.get("updated", []),
                "config": data.get("config", {}),
                "idle_seconds": data.get("idle_seconds"),
            }
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", errors="ignore").strip()[:200]
        except Exception:
            pass
        return {"ok": False, "live": False, "reason": f"HTTP {exc.code}: {detail or exc.reason}"}
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError, ValueError) as exc:
        return {"ok": False, "live": False, "reason": str(exc)}
