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
    assert cfg["profiles"]["pro-l4-24gb"]["load_mode"] == "none"
    assert cfg["profiles"]["pro-l4-24gb"]["batch_size"] == 2048
    assert cfg["profiles"]["pro-l4-24gb"]["ubatch_size"] == 512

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
    assert "--ubatch-size" in cmd and "512" in cmd
    assert "--load-mode" in cmd and "none" in cmd
    assert "--kv-unified" in cmd
    assert "--chat-template-kwargs" in cmd
    assert '{"reasoning_effort": "low"}' in cmd


def test_auth_proxy_self_heal_prunes_old_tool_results_on_overflow() -> None:
    os.environ["PROXY_API_KEY"] = "qwen4_test_secret_key_1234567890"
    try:
        import auth_compat_proxy  # type: ignore

        importlib.reload(auth_compat_proxy)
    except ModuleNotFoundError:
        pytest.skip("fastapi/httpx not installed")

    err_bytes = b'{"error":{"message":"request (32828 tokens) exceeds the available context size (32768 tokens)"}}'
    assert auth_compat_proxy._is_context_overflow_error(400, err_bytes) is True
    assert auth_compat_proxy._is_context_overflow_error(500, err_bytes) is False

    big_dump = "A" * 20000
    payload = {
        "model": "qwen4-35b-a3b",
        "max_tokens": 16384,
        "messages": [
            {"role": "user", "content": "INITIAL WORK ORDER MUST BE PRESERVED"},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "Read", "input": {}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": big_dump}]},
            {"role": "assistant", "content": "turn 2"},
            {"role": "user", "content": "turn 3"},
            {"role": "assistant", "content": "turn 4"},
            {"role": "user", "content": "turn 5"},
            {"role": "assistant", "content": "turn 6"},
            {"role": "user", "content": "LATEST MESSAGE MUST BE PRESERVED"},
        ],
    }
    pruned, reclaimed = auth_compat_proxy._prune_payload_for_context_overflow(
        payload, keep_recent=4, max_tool_result_chars=1000
    )
    assert reclaimed >= 18000
    assert pruned["messages"][0]["content"] == "INITIAL WORK ORDER MUST BE PRESERVED"
    assert pruned["messages"][-1]["content"] == "LATEST MESSAGE MUST BE PRESERVED"
    trimmed_tr = pruned["messages"][2]["content"][0]["content"]
    assert len(trimmed_tr) < 1200
    assert "trimmed by qwen4-proxy" in trimmed_tr
    assert pruned["max_tokens"] <= 4096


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


def test_colab_config_precedence_and_env_roundtrip(tmp_path: Path) -> None:
    import colab_config  # noqa: E402

    env_file = tmp_path / ".env"
    env_file.write_text(
        "COLAB_PROFILE=pro-l4-24gb\n"
        "COLAB_API_KEY=qwen4_keep_this_secret_123456\n"
        "WORKSPACE_DIR=/tmp/my-project\n"
        "COLAB_CTX_SIZE=98304\n"
        "COLAB_REASONING_EFFORT=high\n",
        encoding="utf-8",
    )

    # 1. .env overrides profile default
    eff_env = colab_config.resolve_config(env_path=env_file)
    assert eff_env.ctx_size == 98304 and eff_env.sources["ctx_size"] == ".env"
    assert eff_env.reasoning_effort == "high" and eff_env.sources["reasoning_effort"] == ".env"
    assert eff_env.quant == "UD-IQ4_XS" and eff_env.sources["quant"] == "profile"

    # 2. CLI overrides .env
    eff_cli = colab_config.resolve_config(
        cli_overrides={"ctx_size": 131072, "reasoning_effort": "low", "enable_mtp": False},
        env_path=env_file,
    )
    assert eff_cli.ctx_size == 131072 and eff_cli.sources["ctx_size"] == "cli"
    assert eff_cli.reasoning_effort == "low" and eff_cli.sources["reasoning_effort"] == "cli"
    assert eff_cli.enable_mtp is False and eff_cli.sources["enable_mtp"] == "cli"

    # 3. Switching --profile on CLI adopts the new profile's hardware defaults (ignores stale L4 ctx override)
    eff_t4 = colab_config.resolve_config(cli_overrides={"profile": "free-t4-16gb"}, env_path=env_file)
    assert eff_t4.gpu == "T4"
    assert eff_t4.quant == "UD-IQ2_XXS"
    assert eff_t4.ctx_size == 32768
    assert eff_t4.lazy_mode == "on"

    # 4. Resetting overrides preserves secrets and WORKSPACE_DIR
    colab_config.reset_env_overrides(env_file, profile="pro-l4-24gb")
    saved = colab_config.load_env_file(env_file)
    assert saved["COLAB_API_KEY"] == "qwen4_keep_this_secret_123456"
    assert saved["WORKSPACE_DIR"] == "/tmp/my-project"
    assert "COLAB_CTX_SIZE" not in saved


def test_vram_estimator_flags_oom_and_ram_warnings() -> None:
    import colab_config  # noqa: E402

    safe_l4 = colab_config.resolve_config(env_dict={"COLAB_PROFILE": "pro-l4-24gb"})
    est_l4 = colab_config.estimate_vram_and_speed(safe_l4)
    assert est_l4["status"] == "SAFE"
    assert est_l4["ram_warning"] == ""

    oom_l4_ubatch = colab_config.resolve_config(
        cli_overrides={"profile": "pro-l4-24gb", "ctx_size": 131072, "ubatch_size": 1024, "parallel": 2, "enable_mtp": True},
        env_dict={},
    )
    assert colab_config.estimate_vram_and_speed(oom_l4_ubatch)["status"] == "OOM_RISK"

    oom_t4 = colab_config.resolve_config(
        cli_overrides={"profile": "free-t4-16gb", "quant": "UD-Q8_K_XL", "lazy_mode": "off"},
        env_dict={},
    )
    est_oom = colab_config.estimate_vram_and_speed(oom_t4)
    assert est_oom["status"] == "OOM_RISK"
    assert "host RAM" in est_oom["ram_warning"]


@pytest.mark.asyncio
async def test_colab_tui_interactive_save_and_reset(tmp_path: Path) -> None:
    import colab_config  # noqa: E402
    import colab_tui  # noqa: E402
    from textual.widgets import Button, Select, Static, Switch

    env_file = tmp_path / ".env"
    env_file.write_text(
        "COLAB_PROFILE=pro-l4-24gb\n"
        "COLAB_API_KEY=qwen4_tui_secret_key_987654\n"
        "WORKSPACE_DIR=/tmp/demo\n",
        encoding="utf-8",
    )

    app = colab_tui.Qwen4ConfigApp(env_path=env_file)
    async with app.run_test(size=(120, 44)) as pilot:
        await pilot.pause()
        # Click Free T4 preset -> widgets adopt T4 defaults & lock vLLM FP8
        await pilot.click("#preset-t4")
        await pilot.pause()
        assert app.query_one("#sel-gpu-target", Select).value == "T4"
        assert app.query_one("#sel-quant", Select).value == "UD-IQ2_XXS"
        assert app.query_one("#sel-lazy", Select).value == "on"
        assert app.query_one("#sw-vllm", Switch).disabled is True

        # Click Pro A100 40G preset -> adopts UD-Q6_K_XL & keeps vLLM locked
        await pilot.click("#preset-a100-40")
        await pilot.pause()
        assert app.query_one("#sel-quant", Select).value == "UD-Q6_K_XL"
        assert app.query_one("#sw-vllm", Switch).disabled is True

        # Click H100 FP8 preset -> unlocks & enables vLLM FP8, greys out GGUF controls
        await pilot.click("#preset-h100")
        await pilot.pause()
        assert app.query_one("#sw-vllm", Switch).disabled is False
        assert app.query_one("#sw-vllm", Switch).value is True
        assert app.query_one("#sel-quant", Select).disabled is True

        # Click Pro L4 preset, customize ctx=98304, reasoning=high, toggle MTP off, and save
        await pilot.click("#preset-l4")
        await pilot.pause()
        app.query_one("#sel-ctx", Select).value = 98304
        app.query_one("#sel-reasoning", Select).value = "high"
        app.query_one("#sw-mtp", Switch).value = False
        await pilot.pause()

        vram_text = str(app.query_one("#vram-detail", Static).render())
        assert "NVIDIA L4" in vram_text
        assert app.query_one("#btn-launch", Button).disabled is False

        await pilot.press("ctrl+s")
        await pilot.pause()

        saved = colab_config.load_env_file(env_file)
        assert saved["COLAB_PROFILE"] == "pro-l4-24gb"
        assert saved["COLAB_CTX_SIZE"] == "98304"
        assert saved["COLAB_REASONING_EFFORT"] == "high"
        assert saved["COLAB_ENABLE_MTP"] == "0"
        assert saved["COLAB_API_KEY"] == "qwen4_tui_secret_key_987654"
        assert saved["WORKSPACE_DIR"] == "/tmp/demo"


@pytest.mark.asyncio
async def test_colab_tui_adversarial_unbreakable_guards(tmp_path: Path) -> None:
    """Try every way to break the TUI: corrupted .env, OOM combos, RAM hazards, ubatch>batch, blank session."""
    import colab_config  # noqa: E402
    import colab_tui  # noqa: E402
    from textual.widgets import Button, Input, Select

    # 1. Start with a deliberately corrupted .env file -> must recover cleanly without crashing
    env_file = tmp_path / ".env"
    env_file.write_text(
        "COLAB_PROFILE=nonexistent-gpu\n"
        "COLAB_QUANT=GARBAGE_QUANT\n"
        "COLAB_CTX_SIZE=not_a_number\n"
        "COLAB_API_KEY=qwen4_keep_secret_abc123456\n",
        encoding="utf-8",
    )

    app = colab_tui.Qwen4ConfigApp(env_path=env_file)
    async with app.run_test(size=(90, 34)) as pilot:
        await pilot.pause()
        assert app.cfg.profile == "pro-l4-24gb"

        # 2. Try to force catastrophic OOM + RAM overflow on Free T4 (UD-Q8_K_XL + lazy=off + ubatch=1024)
        await pilot.click("#preset-t4")
        await pilot.pause()
        app.query_one("#sel-quant", Select).value = "UD-Q8_K_XL"
        app.query_one("#sel-lazy", Select).value = "off"
        app.query_one("#sel-batch", Select).value = 512
        app.query_one("#sel-ubatch", Select).value = 1024
        await pilot.pause()

        # ubatch must auto-clamp <= batch
        assert int(app.query_one("#sel-ubatch", Select).value) <= int(app.query_one("#sel-batch", Select).value)
        # Launch button MUST be blocked on OOM/RAM hazard
        assert app.query_one("#btn-launch", Button).disabled is True
        # Pressing Ctrl+U MUST NOT exit/launch when unsafe
        await pilot.press("ctrl+u")
        await pilot.pause()
        assert app.is_running is True

        # 3. Clear session name completely -> must never break or save blank
        app.query_one("#in-session", Input).value = ""
        await pilot.pause()

        # 4. Ctrl+F Auto-Fix MUST repair everything into a SAFE T4 config and re-enable launch
        await pilot.press("ctrl+f")
        await pilot.pause()
        assert app.query_one("#sel-quant", Select).value == "UD-IQ2_XXS"
        assert app.query_one("#sel-lazy", Select).value == "on"
        assert app.query_one("#btn-launch", Button).disabled is False

        # 5. Break it again and press Ctrl+S -> Save MUST auto-repair before persisting to .env!
        app.query_one("#sel-quant", Select).value = "UD-Q8_K_XL"
        await pilot.pause()
        assert app.query_one("#btn-launch", Button).disabled is True
        await pilot.press("ctrl+s")
        await pilot.pause()

        saved = colab_config.load_env_file(env_file)
        assert saved["COLAB_QUANT"] == "UD-IQ2_XXS"
        assert saved["COLAB_LAZY_MODE"] == "on"
        assert saved["COLAB_SESSION"] == "qwen4-worker"
        assert saved["COLAB_API_KEY"] == "qwen4_keep_secret_abc123456"


def test_get_session_hardware_parses_gpu_and_shape(monkeypatch: pytest.MonkeyPatch) -> None:
    import types
    import colab_remote  # noqa: E402

    fake_out = "[qwen4-worker] gpu-l4-s-abc | Hardware: L4 | Shape: Standard | Variant: GPU | Status: IDLE\n"
    monkeypatch.setattr(
        colab_remote,
        "run_colab",
        lambda *_a, **_kw: types.SimpleNamespace(returncode=0, stdout=fake_out, stderr=""),
    )
    exists, gpu, shape = colab_remote.get_session_hardware("colab", "qwen4-worker", "oauth2")
    assert exists is True
    assert gpu == "L4"
    assert shape == "Standard"


def test_deterministic_checks_and_stream_json_parser(tmp_path: Path) -> None:
    import watch  # noqa: E402

    # Forbidden files guard (allows .env.example, catches .env & secrets)
    bad = dispatch.detect_forbidden_files([".env", ".env.example", "keys/id.pem", "src/app.py", "audit_logs/x.json"])
    assert bad == [".env", "audit_logs/x.json", "keys/id.pem"]

    # Test declaration counter
    tfile = tmp_path / "test_demo.py"
    tfile.write_text("def test_one(): pass\nasync def test_two(): pass\n", encoding="utf-8")
    assert dispatch.count_test_declarations(tmp_path) == 2

    # Pytest & node:test summary parser
    ps = dispatch.parse_test_summary("====== 28 passed, 1 skipped in 0.04s ======")
    assert ps == {"parsed": True, "passed": 28, "failed": 0, "skipped": 1, "errors": 0}
    ns = dispatch.parse_test_summary("# tests 12\n# pass 11\n# fail 1\n# skipped 0\n")
    assert ns == {"parsed": True, "passed": 11, "failed": 1, "skipped": 0, "errors": 0}

    # Report completeness marker
    assert dispatch.detect_report_status("Summary done.\n**REPORT COMPLETE**\n") == "complete"
    assert dispatch.detect_report_status("Cut short mid-sentence...") == "partial"

    # stream-json NDJSON extraction & watch formatting
    ndjson = [
        '{"type":"system","subtype":"init","model":"qwen4-35b-a3b","cwd":"/workspace"}',
        '{"type":"assistant","message":{"content":[{"type":"tool_use","name":"Read","input":{"file_path":"a.py"}},{"type":"tool_use","name":"Edit","input":{"file_path":"a.py"}}]}}',
        '{"type":"user","message":{"content":[{"type":"tool_result","is_error":true,"content":"file not found"}]}}',
        '{"type":"result","subtype":"success","is_error":false,"duration_ms":4200,"num_turns":3,"result":"Done.\\nREPORT COMPLETE","usage":{"input_tokens":1000,"cache_read_input_tokens":9000,"output_tokens":450}}',
    ]
    tel = dispatch.extract_stream_telemetry(ndjson)
    assert tel["tool_calls"] == 2
    assert tel["tool_fails"] == 1
    assert tel["cache_hit_pct"] == 90.0
    assert tel["num_turns"] == 3

    # Default watch hides Read, shows Edit and errors; --all shows Read too
    default_lines = [ln for raw in ndjson for ln in watch.format_stream_event(raw, show_all=False)]
    all_lines = [ln for raw in ndjson for ln in watch.format_stream_event(raw, show_all=True)]
    assert any("EDIT" in l for l in default_lines)
    assert not any("read " in l for l in default_lines)
    assert any("read " in l for l in all_lines)
    assert any("!ERR" in l for l in default_lines)


def test_rubric_scorer_enforces_script_checks_and_builds_index(tmp_path: Path) -> None:
    import json
    import index_runs  # noqa: E402
    import score  # noqa: E402

    run_dir = tmp_path / "20261213T000000Z_demo_abcd"
    run_dir.mkdir()

    def _base_criteria() -> dict:
        return {cid: {"pass": f"Verified {cid} with concrete test output."} for cid in score.CRITERIA_TO_DIM}

    # 1. Valid clean run with 1 minor Implementer finding + 1 major Planner finding (Planner must NOT penalize Qwen)
    report = {
        "run_id": run_dir.name,
        "mode": "code",
        "status": "COMPLETED_PENDING_SUPERVISOR_AUDIT",
        "changed_files": ["sandbox/a.py"],
        "diff_stats": {"lines": 20, "added": 18, "removed": 0},
        "checks": {
            "repo_changed": True,
            "read_only_violation": False,
            "forbidden_files_touched": [],
            "tests_before": 5,
            "tests_after": 7,
            "test_count_shrunk": False,
            "test_summary": {"parsed": True, "passed": 7, "failed": 0, "skipped": 0, "errors": 0},
            "report_status": "complete",
        },
        "worker": {
            "latency_seconds": 42.5,
            "num_turns": 4,
            "tool_calls": 9,
            "tool_fails": 0,
            "usage": {"input_tokens": 2000, "cache_read_input_tokens": 18000, "output_tokens": 900},
        },
        "test_execution": {"ran": True, "exit_code": 0},
    }
    (run_dir / "audit_report.json").write_text(json.dumps(report), encoding="utf-8")

    crit = _base_criteria()
    crit["Q2"] = {
        "findings": [
            {"severity": "minor", "root_cause": "Implementer", "where": "sandbox/a.py:10", "what": "Duplicated helper expression", "fix": "Extract helper"},
            {"severity": "major", "root_cause": "Planner", "where": "work_order.en.md", "what": "Ambiguous wording in brief", "fix": "Clarify spec"},
        ]
    }
    score_json = {
        "implementer": "qwen4-35b-a3b",
        "evaluator": "supervisor",
        "verdict": "TRUSTED",
        "plan": [{"id": "C1", "item": "Implement parser", "importance": 3, "completion": 100, "evidence": "sandbox/a.py:1-20"}],
        "criteria": crit,
        "planner_assessment": "Clear checklist.",
        "overall": "Solid implementation with one minor style issue.",
        "limitations": "None.",
    }
    (run_dir / "score.json").write_text(json.dumps(score_json), encoding="utf-8")

    res, eval_md = score.score_run(run_dir)
    # Q2 has 1 minor Implementer finding -> Code Quality grade 3/4 (11.25/15) -> total 96.25/100!
    assert res["total_score"] == 96.25
    assert res["acceptance"] == "Accepted with Minor Fixes"
    assert res["counted_defects"] == {"critical": 0, "major": 0, "minor": 1}
    assert "96.25 / 100" in eval_md

    # Write score_result.json and rebuild INDEX.md
    (run_dir / "score_result.json").write_text(json.dumps(res), encoding="utf-8")
    idx_path = index_runs.rebuild_index(tmp_path)
    idx_text = idx_path.read_text(encoding="utf-8")
    assert "96.2" in idx_text or "96.3" in idx_text
    assert "7P/0F/0S" in idx_text

    # 2. Negative check: score.py MUST refuse I2=pass when tests shrank or failed!
    report["checks"]["test_count_shrunk"] = True
    (run_dir / "audit_report.json").write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match="I2 MUST record 'findings'"):
        score.score_run(run_dir)






