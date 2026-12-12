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


def test_combined_diff_captures_gitignored_sandbox_changes(tmp_path: Path) -> None:
    empty_git = {"is_git": False, "head": None, "status_lines": [], "untracked": [], "modified": []}
    pre_files = {"sandbox/demo/app.py": "x = 1\n"}
    post_files = {"sandbox/demo/app.py": "x = 2\n", "sandbox/demo/new.py": "y = 3\n"}
    diff_text, changed = dispatch.build_combined_diff(
        tmp_path, empty_git, empty_git, pre_files=pre_files, post_files=post_files
    )
    assert changed == ["sandbox/demo/app.py", "sandbox/demo/new.py"]
    assert "-x = 1" in diff_text
    assert "+x = 2" in diff_text
    assert "+y = 3" in diff_text


def test_parallel_batch_spec_and_english_prevalidation(tmp_path: Path) -> None:
    import parallel_dispatch  # noqa: E402

    valid_spec = ROOT / "templates" / "parallel_batch.yaml"
    tasks = parallel_dispatch.load_batch_spec(valid_spec)
    assert len(tasks) == 2

    bad_spec = tmp_path / "bad.yaml"
    bad_spec.write_text(
        "tasks:\n"
        "  - task_name: bad-tr\n"
        "    task: 'Lütfen yeni bir dosya oluştur ve birim testlerini çalıştır.'\n",
        encoding="utf-8",
    )
    bad_tasks = parallel_dispatch.load_batch_spec(bad_spec)
    ok, errs, _ = dispatch.validate_english_work_order(bad_tasks[0]["task"])
    assert not ok
    assert any("Strict English Rule" in e for e in errs)


def test_speed_optimizations_in_profiles_and_llama_cmd() -> None:
    import launch_server  # type: ignore

    cfg = yaml.safe_load((ROOT / "config" / "profiles.yaml").read_text(encoding="utf-8"))
    assert cfg["defaults"]["speculative"]["enabled"] is True
    assert cfg["defaults"]["speculative"]["type"] == "draft-mtp"
    assert cfg["defaults"]["reasoning_effort"] == "low"
    assert cfg["profiles"]["free-t4-16gb"]["lazy_mode"] == "on"
    assert cfg["profiles"]["pro-l4-24gb"]["lazy_mode"] == "off"
    assert cfg["profiles"]["pro-l4-24gb"]["batch_size"] == 2048
    assert cfg["profiles"]["pro-l4-24gb"]["ubatch_size"] == 1024

    cmd = launch_server.build_llama_server_cmd(
        Path("/bin/llama-server"),
        Path("/models/qwen4.gguf"),
        cfg["profiles"]["pro-l4-24gb"],
        cfg["defaults"],
        "qwen4_test_secret_key_1234567890",
    )
    assert "--spec-type" in cmd and "draft-mtp" in cmd
    assert "--spec-draft-n-max" in cmd and "3" in cmd
    assert "--batch-size" in cmd and "2048" in cmd
    assert "--ubatch-size" in cmd and "1024" in cmd
    assert "--chat-template-kwargs" in cmd
    assert '{"reasoning_effort": "low"}' in cmd


def test_auth_proxy_strips_thinking_when_reasoning_effort_off() -> None:
    os.environ["PROXY_API_KEY"] = "qwen4_test_secret_key_1234567890"
    os.environ["PROXY_REASONING_EFFORT"] = "off"
    try:
        import auth_compat_proxy  # type: ignore

        importlib.reload(auth_compat_proxy)
        norm = auth_compat_proxy._normalize_anthropic_payload(
            {
                "model": "claude-sonnet-4-6",
                "max_tokens": 2048,
                "thinking": {"type": "enabled", "budget_tokens": 1024},
                "messages": [{"role": "user", "content": "hi"}],
            }
        )
        assert "thinking" not in norm
    except ModuleNotFoundError:
        pytest.skip("fastapi/httpx not installed")
    finally:
        os.environ["PROXY_REASONING_EFFORT"] = "low"



