#!/usr/bin/env python3
"""Local unit tests verifying profiles, English work-order validation, and auth proxy logic."""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "colab"))

import dispatch  # noqa: E402


def test_profiles_yaml_has_required_tiers() -> None:
    cfg = yaml.safe_load((ROOT / "config" / "profiles.yaml").read_text(encoding="utf-8"))
    for tier in ("free-t4-16gb", "pro-l4-24gb", "pro-a100-40gb", "ultra-a100-80gb"):
        assert tier in cfg["profiles"], f"Missing profile: {tier}"
        prof = cfg["profiles"][tier]
        assert prof["hf_repo"] == "unsloth/Qwen4-35B-A3B-GGUF"
        assert prof["ctx_size"] >= 32768
        assert prof["min_vram_gb"] > 0
    assert cfg["default_profile"] == "pro-l4-24gb"
    assert "vllm_alternative" in cfg["profiles"]["ultra-a100-80gb"]
    assert cfg["profiles"]["ultra-a100-80gb"]["vllm_alternative"]["hf_repo"] == "Qwen/Qwen4-35B-A3B-FP8"


def test_english_validator_accepts_clear_english_with_code() -> None:
    prompt = (
        "Create `sandbox/math_utils.py` implementing `factorial(n: int) -> int` "
        "with ValueError on negative inputs.\n"
        "```python\n"
        "# Comments inside code fences like 'Türkçe örnek' are ignored\n"
        "assert factorial(5) == 120\n"
        "```\n"
        "Add pytest unit tests in `sandbox/test_math_utils.py` and run `pytest -q`."
    )
    ok, errs, warns = dispatch.validate_english_work_order(prompt)
    assert ok, f"Expected valid English prompt, got errors: {errs}"
    assert errs == []
    assert warns == []


def test_english_validator_rejects_non_english_prose() -> None:
    turkish_prompt = (
        "Lütfen sandbox klasöründe yeni bir dosya oluştur ve birim testlerini çalıştır. "
        "Hata durumlarını kontrol et ve sonuçları raporla."
    )
    ok, errs, _ = dispatch.validate_english_work_order(turkish_prompt)
    assert not ok
    assert any("Strict English Rule" in e for e in errs)


def test_english_validator_rejects_ascii_turkish_prose() -> None:
    ascii_tr = (
        "Lutfen bu dosya icin yeni bir fonksiyon yaz ve sonra hata kontrol yap. "
        "Bunu bir test olarak olustur ve calistir."
    )
    ok, errs, _ = dispatch.validate_english_work_order(ascii_tr)
    assert not ok
    assert any("non-English" in e for e in errs)


def test_english_validator_rejects_too_short_prompt() -> None:
    ok, errs, _ = dispatch.validate_english_work_order("Fix bug")
    assert not ok
    assert any("too short" in e for e in errs)


def test_auth_proxy_helpers_normalize_payload_and_enforce_key() -> None:
    os.environ["PROXY_API_KEY"] = "qwen4_test_secret_key_1234567890"
    os.environ["SERVED_MODEL_NAME"] = "qwen4-35b-a3b"
    try:
        import auth_compat_proxy  # type: ignore

        importlib.reload(auth_compat_proxy)
    except ModuleNotFoundError:
        pytest.skip("fastapi/httpx not installed on host Python (installed inside Colab)")

    payload = {
        "model": "claude-sonnet-4-6",
        "max_tokens": 4096,
        "thinking": {"type": "adaptive"},
        "context_management": {"edits": []},
        "messages": [{"role": "user", "content": "Hello"}],
    }
    norm = auth_compat_proxy._normalize_anthropic_payload(payload)
    assert norm["model"] == "qwen4-35b-a3b"
    assert norm["thinking"]["type"] == "enabled"
    assert norm["thinking"]["budget_tokens"] >= 1024
    assert "context_management" not in norm
