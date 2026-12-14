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
        assert saved["COLAB_GUARD_ENABLED"] == "1"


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
        '{"type":"assistant","message":{"content":[{"type":"tool_use","name":"Read","input":{"file_path":"a.py"}},{"type":"tool_use","name":"Edit","input":{"file_path":"a.py"}},{"type":"tool_use","name":"Bash","input":{"__unparsedToolInput":{"raw":"cat > big.js <<EOF","len":1928}}}]}}',
        '{"type":"user","message":{"content":[{"type":"tool_result","is_error":true,"content":"file not found"}]}}',
        '{"type":"result","subtype":"success","is_error":false,"duration_ms":4200,"num_turns":3,"result":"Done.\\nREPORT COMPLETE","usage":{"input_tokens":1000,"cache_read_input_tokens":9000,"output_tokens":450}}',
    ]
    tel = dispatch.extract_stream_telemetry(ndjson)
    assert tel["tool_calls"] == 3
    assert tel["tool_fails"] == 1
    assert tel["unparsed_tool_inputs"] == 1
    assert tel["unparsed_tool_names"] == {"Bash": 1}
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


# ---------------------------------------------------------------------------
# C2: multi-runner deterministic test-summary parser
# ---------------------------------------------------------------------------


def test_parse_test_summary_pytest_and_node_test_intact() -> None:
    ps = dispatch.parse_test_summary("====== 28 passed, 1 skipped in 0.04s ======")
    assert ps == {"parsed": True, "passed": 28, "failed": 0, "skipped": 1, "errors": 0}

    pf = dispatch.parse_test_summary("=== short test summary info ===\n1 failed, 12 passed in 1.5s\n")
    assert pf == {"parsed": True, "passed": 12, "failed": 1, "skipped": 0, "errors": 0}

    ns = dispatch.parse_test_summary("# tests 12\n# pass 11\n# fail 1\n# skipped 0\n")
    assert ns == {"parsed": True, "passed": 11, "failed": 1, "skipped": 0, "errors": 0}

    empty = dispatch.parse_test_summary("no test output at all\n")
    assert empty == {"parsed": False, "passed": 0, "failed": 0, "skipped": 0, "errors": 0}


def test_parse_test_summary_cargo_single_and_multi_crate() -> None:
    single = dispatch.parse_test_summary(
        "running 14 tests\n"
        "test result: ok. 12 passed; 0 failed; 2 ignored; 0 measured; 0 filtered out; finished in 0.05s\n"
    )
    assert single == {"parsed": True, "passed": 12, "failed": 0, "skipped": 2, "errors": 0}

    # Multiple crates: results must be summed, ignored mapped to skipped
    multi = dispatch.parse_test_summary(
        "running 5 tests\n"
        "test result: ok. 5 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out\n"
        "running 3 tests\n"
        "test result: FAILED. 1 passed; 1 failed; 1 ignored; 0 measured; 0 filtered out\n"
        "test result: ok. 6 passed; 0 failed; 0 ignored; 0 measured; 2 filtered out\n"
    )
    assert multi == {"parsed": True, "passed": 12, "failed": 1, "skipped": 1, "errors": 0}


def test_parse_test_summary_jest_and_vitest() -> None:
    jest = dispatch.parse_test_summary(
        "Test Suites: 1 failed, 1 passed, 2 total\n"
        "Tests:       1 failed, 2 skipped, 15 passed, 18 total\n"
        "Snapshots:   0 total\n"
    )
    assert jest == {"parsed": True, "passed": 15, "failed": 1, "skipped": 2, "errors": 0}

    vitest_all = dispatch.parse_test_summary("      Tests  12 passed (12)\n   Duration  1.20s\n")
    assert vitest_all == {"parsed": True, "passed": 12, "failed": 0, "skipped": 0, "errors": 0}

    vitest_mixed = dispatch.parse_test_summary("      Tests  1 failed | 10 passed | 2 skipped (13)\n")
    assert vitest_mixed == {"parsed": True, "passed": 10, "failed": 1, "skipped": 2, "errors": 0}


def test_parse_test_summary_go_test() -> None:
    go_out = (
        "=== RUN   TestAdd\n"
        "--- PASS: TestAdd (0.00s)\n"
        "=== RUN   TestSub\n"
        "--- PASS: TestSub (0.00s)\n"
        "=== RUN   TestBroken\n"
        "--- FAIL: TestBroken (0.01s)\n"
        "=== RUN   TestSkipped\n"
        "--- SKIP: TestSkipped (0.00s)\n"
        "FAIL\texample/pkg\t0.020s\n"
    )
    assert dispatch.parse_test_summary(go_out) == {
        "parsed": True, "passed": 2, "failed": 1, "skipped": 1, "errors": 0,
    }

    # go test without --- lines must not be parsed
    assert dispatch.parse_test_summary("ok  \texample/pkg\t0.010s\n")["parsed"] is False


# ---------------------------------------------------------------------------
# C1: render_audit_markdown truncation notice + final_response artifact
# ---------------------------------------------------------------------------


def _make_report(result_text: str) -> dict:
    return {
        "run_id": "20261213T000000Z_demo_abcd",
        "timestamp_utc": "2026-12-13T00:00:00+00:00",
        "mode": "code",
        "status": "COMPLETED_PENDING_SUPERVISOR_AUDIT",
        "profile": "pro-l4-24gb",
        "model": "qwen4-35b-a3b",
        "container_workdir": "/workspace",
        "revision_of": None,
        "changed_files": ["sandbox/a.py"],
        "diff_stats": {"lines": 10, "added": 9, "removed": 0},
        "checks": {
            "repo_changed": True,
            "read_only_violation": False,
            "forbidden_files_touched": [],
            "tests_before": 1,
            "tests_after": 2,
            "test_count_shrunk": False,
            "test_summary": {"parsed": True, "passed": 2, "failed": 0, "skipped": 0},
            "report_status": "complete",
        },
        "worker": {
            "exit_code": 0,
            "stalled": False,
            "latency_seconds": 1.0,
            "num_turns": 2,
            "tool_calls": 3,
            "tool_fails": 0,
            "cache_hit_pct": 0.0,
            "usage": {},
            "result_text": result_text,
            "stderr": "",
        },
        "test_execution": {"ran": False, "command": "", "exit_code": None, "duration_seconds": 0.0, "output_file": ""},
        "artifacts": {
            "diff": "/audit/20261213T000000Z_demo_abcd/changes.diff",
            "transcript": "/audit/20261213T000000Z_demo_abcd/transcript.jsonl",
            "final_response": "/audit/20261213T000000Z_demo_abcd/final_response.md",
        },
    }


def test_render_audit_markdown_truncation_notice_points_to_final_response() -> None:
    long_text = "X" * 5000
    md = dispatch.render_audit_markdown(_make_report(long_text))
    # Inline preview is capped at 4000 chars
    assert "X" * 4000 in md
    assert "X" * 4001 not in md
    # Full artifact path listed under Artifacts section
    assert "## Artifacts" in md
    assert "`/audit/20261213T000000Z_demo_abcd/final_response.md`" in md
    # Truncation notice right after the code block points to final_response.md
    assert "TRUNCATED" in md
    assert md.index("TRUNCATED") > md.index("```text")
    assert "final_response.md" in md.split("```text", 1)[1]

    # Short result -> no truncation notice
    short_md = dispatch.render_audit_markdown(_make_report("All done.\nREPORT COMPLETE"))
    assert "TRUNCATED" not in short_md


# ---------------------------------------------------------------------------
# C3: prune_audit_logs dry-run, real deletion, INDEX.md preservation & rebuild
# ---------------------------------------------------------------------------


def _make_run_dir(audit_root: Path, run_id: str) -> Path:
    import json  # noqa: E402
    run_dir = audit_root / run_id
    run_dir.mkdir(parents=True)
    (run_dir / "audit_report.json").write_text(
        json.dumps({"run_id": run_id, "mode": "code", "status": "COMPLETED_PENDING_SUPERVISOR_AUDIT"}),
        encoding="utf-8",
    )
    return run_dir


def test_prune_audit_logs_dry_run_and_real_deletion(tmp_path: Path) -> None:
    import index_runs  # noqa: E402
    import prune_logs  # noqa: E402

    audit_root = tmp_path / "audit_logs"
    audit_root.mkdir()
    run_ids = [
        "20261201T000000Z_task_aaa1",
        "20261202T000000Z_task_bbb2",
        "20261203T000000Z_task_ccc3",
        "20261204T000000Z_task_ddd4",
        "20261205T000000Z_task_eee5",
    ]
    for rid in run_ids:
        _make_run_dir(audit_root, rid)
    index_runs.rebuild_index(audit_root)
    index_path = audit_root / "INDEX.md"
    assert index_path.exists()
    (audit_root / "notes.txt").write_text("keep me", encoding="utf-8")

    # 1. Dry-run: reports deletions but removes nothing, INDEX.md untouched
    summary = prune_logs.prune_audit_logs(audit_root, keep=2, dry_run=True)
    assert summary["dry_run"] is True
    assert summary["kept"] == [run_ids[4], run_ids[3]]
    assert set(summary["deleted"]) == {run_ids[0], run_ids[1], run_ids[2]}
    assert all((audit_root / rid).is_dir() for rid in run_ids)
    assert index_path.exists()

    # 2. Real deletion: keeps 2 newest, removes 3 oldest, preserves INDEX.md & other files
    summary = prune_logs.prune_audit_logs(audit_root, keep=2, dry_run=False)
    assert summary["dry_run"] is False
    assert summary["kept"] == [run_ids[4], run_ids[3]]
    assert set(summary["deleted"]) == {run_ids[0], run_ids[1], run_ids[2]}
    for rid in run_ids[:3]:
        assert not (audit_root / rid).exists()
    for rid in run_ids[3:]:
        assert (audit_root / rid).is_dir()
    assert index_path.exists()
    assert (audit_root / "notes.txt").read_text(encoding="utf-8") == "keep me"

    # 3. INDEX.md rebuilt: deleted runs absent, kept runs present
    idx_text = index_path.read_text(encoding="utf-8")
    for rid in run_ids[:3]:
        assert rid not in idx_text
    for rid in run_ids[3:]:
        assert rid in idx_text

    # 4. keep=0 deletes all runs but never INDEX.md or non-run files
    summary = prune_logs.prune_audit_logs(audit_root, keep=0, dry_run=False)
    assert summary["kept"] == []
    assert set(summary["deleted"]) == {run_ids[3], run_ids[4]}
    assert not any((audit_root / rid).exists() for rid in run_ids)
    assert index_path.exists()

    # 5. Non-run directories with timestamp-ish but non-run names are ignored (no audit report, no TS prefix)
    stray = audit_root / "random_dir"
    stray.mkdir()
    (stray / "audit_report.json").write_text("{}", encoding="utf-8")
    summary = prune_logs.prune_audit_logs(audit_root, keep=0, dry_run=False)
    assert summary["deleted"] == ["random_dir"]  # contains audit_report.json -> run dir
    assert not stray.exists()

    # 6. keep < 0 rejected
    with pytest.raises(ValueError):
        prune_logs.prune_audit_logs(audit_root, keep=-1)








def test_auth_proxy_idle_tracking_and_watchdog(monkeypatch: pytest.MonkeyPatch) -> None:
    """C1: touch_activity/idle_seconds/check_idle_shutdown helpers (no real sleep or SIGTERM)."""
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    os.environ["PROXY_API_KEY"] = "qwen4_test_secret_key_1234567890"
    os.environ["PROXY_IDLE_TIMEOUT_MINUTES"] = "0"
    import auth_compat_proxy  # type: ignore

    importlib.reload(auth_compat_proxy)

    clock = {"t": 1000.0}
    monkeypatch.setattr(auth_compat_proxy.time, "monotonic", lambda: clock["t"])
    monkeypatch.setattr(auth_compat_proxy, "_last_activity_ts", 1000.0)

    # touch_activity() resets the idle clock to the current monotonic reading
    clock["t"] = 1060.0
    auth_compat_proxy.touch_activity()
    assert auth_compat_proxy._last_activity_ts == 1060.0
    assert auth_compat_proxy.idle_seconds() == 0.0

    # idle_seconds() grows with the clock and is never negative
    clock["t"] = 1090.0
    assert auth_compat_proxy.idle_seconds() == 30.0
    clock["t"] = 1050.0  # clock moved backwards -> clamped to 0.0
    assert auth_compat_proxy.idle_seconds() == 0.0

    # Disabled timeout (<= 0) never triggers shutdown even when long idle
    calls: list[int] = []
    clock["t"] = 100000.0
    assert auth_compat_proxy.check_idle_shutdown(0.0, on_shutdown=lambda: calls.append(1)) is False
    assert auth_compat_proxy.check_idle_shutdown(-5.0, on_shutdown=lambda: calls.append(1)) is False
    assert calls == []

    # Below threshold -> False, callback not invoked
    auth_compat_proxy.touch_activity()  # resets to t=100000.0
    clock["t"] = 100000.0 + 59.0
    assert auth_compat_proxy.check_idle_shutdown(1.0, on_shutdown=lambda: calls.append(1)) is False
    assert calls == []

    # At/above threshold -> True and callback invoked exactly once
    clock["t"] = 100000.0 + 61.0
    assert auth_compat_proxy.check_idle_shutdown(1.0, on_shutdown=lambda: calls.append(1)) is True
    assert calls == [1]
    assert auth_compat_proxy.check_idle_shutdown(1.0, on_shutdown=lambda: calls.append(2)) is True
    assert calls == [1, 2]

    # Module constant defaults to disabled when env var unset
    del os.environ["PROXY_IDLE_TIMEOUT_MINUTES"]
    importlib.reload(auth_compat_proxy)
    assert auth_compat_proxy.PROXY_IDLE_TIMEOUT_MINUTES == 0.0
    assert callable(auth_compat_proxy.touch_activity)
    assert isinstance(auth_compat_proxy.idle_seconds(), float)


def test_build_reconnect_script_valid_python_and_payload() -> None:
    """C3: build_reconnect_script() emits compilable snippets for quick & named tunnel modes."""
    import colab_remote

    quick = colab_remote.build_reconnect_script(proxy_port=18080)
    compile(quick, "<string>", "exec")
    assert "QWEN4_RECONNECT_JSON" in quick
    assert "trycloudflare" in quick
    assert "18080" in quick
    assert "--url" in quick

    named = colab_remote.build_reconnect_script(
        proxy_port=19090, cf_token="tok123", cf_static_url="https://qwen4.example.com"
    )
    compile(named, "<string>", "exec")
    assert "QWEN4_RECONNECT_JSON" in named
    assert "tok123" in named
    assert "qwen4.example.com" in named
    assert "--token" in named

    # Custom port is interpolated into the generated snippet
    assert "PROXY_PORT = 19090" in named


# ---------------------------------------------------------------------------
# C1: scripts/merge_worktree.py — safe git worktree branch merge helper
# ---------------------------------------------------------------------------

def _git(repo: Path, *args: str) -> str:
    import subprocess

    proc = subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True, check=True
    )
    return proc.stdout.strip()


def _init_git_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test User")
    (repo / "base.txt").write_text("base\n", encoding="utf-8")
    _git(repo, "add", "base.txt")
    _git(repo, "commit", "-qm", "init")


def _make_worker_branch(repo: Path, slug: str, content: str) -> None:
    _git(repo, "checkout", "-qb", f"qwen4/{slug}")
    (repo / "feature.txt").write_text(content + "\n", encoding="utf-8")
    _git(repo, "add", "feature.txt")
    _git(repo, "commit", "-qm", f"feat {slug}")
    _git(repo, "checkout", "-q", "main")


def test_merge_worktree_lists_and_resolves_qwen_branches(tmp_path: Path) -> None:
    """C1a: list qwen4/* branches; resolve exact and suffix slugs; reject ambiguous/unknown."""
    import merge_worktree

    repo = tmp_path / "repo"
    _init_git_repo(repo)
    _make_worker_branch(repo, "feature-one", "one")
    _make_worker_branch(repo, "feature-two", "two")
    _git(repo, "branch", "unrelated")

    branches = merge_worktree.list_worker_branches(repo)
    assert branches == ["qwen4/feature-one", "qwen4/feature-two"]

    assert merge_worktree.resolve_branch(repo, "qwen4/feature-one") == "qwen4/feature-one"
    assert merge_worktree.resolve_branch(repo, "feature-one") == "qwen4/feature-one"
    assert merge_worktree.resolve_branch(repo, "feature-two") == "qwen4/feature-two"

    with pytest.raises(ValueError):
        merge_worktree.resolve_branch(repo, "feature")  # substring matches both
    with pytest.raises(ValueError):
        merge_worktree.resolve_branch(repo, "missing")  # no match


def test_merge_worktree_rejects_dirty_and_reports_dry_run(tmp_path: Path) -> None:
    """C1b: refuse dirty working tree (unless dry_run); dry-run reports status without merging."""
    import merge_worktree

    repo = tmp_path / "repo"
    _init_git_repo(repo)
    _make_worker_branch(repo, "feat-x", "x")

    result = merge_worktree.merge_worker_branch(repo, "feat-x", dry_run=True)
    assert result == {
        "branch": "qwen4/feat-x",
        "mode": "merge",
        "dry_run": True,
        "merged": False,
        "dirty": False,
        "commits_ahead": 1,
    }

    (repo / "base.txt").write_text("dirty\n", encoding="utf-8")

    with pytest.raises(RuntimeError):
        merge_worktree.merge_worker_branch(repo, "feat-x")

    dry = merge_worktree.merge_worker_branch(repo, "feat-x", dry_run=True)
    assert dry["dirty"] is True
    assert dry["merged"] is False

    # main branch must not have advanced despite the attempted merges
    assert "feat-x" in _git(repo, "branch", "--list", "qwen4/*")


def test_merge_worktree_merges_and_deletes_with_worktree(tmp_path: Path) -> None:
    """C1c: clean merge fast-forwards/merges; --delete removes branch and its worktree."""
    import merge_worktree

    repo = tmp_path / "repo"
    _init_git_repo(repo)
    _make_worker_branch(repo, "life-of-branch", "life")

    wt = tmp_path / "wt-life"
    _git(repo, "worktree", "add", "-q", str(wt), "qwen4/life-of-branch")

    result = merge_worktree.merge_worker_branch(repo, "life-of-branch", delete_after=True)
    assert result == {
        "branch": "qwen4/life-of-branch",
        "mode": "merge",
        "dry_run": False,
        "merged": True,
        "deleted": True,
    }
    assert "life" in (repo / "feature.txt").read_text(encoding="utf-8")
    assert merge_worktree.list_worker_branches(repo) == []
    assert not wt.exists()


def test_merge_worktree_aborts_cleanly_on_conflict(tmp_path: Path) -> None:
    """C1d: conflicting merges abort via 'git merge --abort' and raise RuntimeError."""
    import merge_worktree

    repo = tmp_path / "repo"
    _init_git_repo(repo)
    _make_worker_branch(repo, "conflict", "branch version")
    # Diverge main on the same file so the merge conflicts.
    (repo / "feature.txt").write_text("main version\n", encoding="utf-8")
    _git(repo, "add", "feature.txt")
    _git(repo, "commit", "-qm", "main change")

    with pytest.raises(RuntimeError):
        merge_worktree.merge_worker_branch(repo, "conflict")

    # Abort must have restored a clean tree with no in-progress merge state.
    assert _git(repo, "status", "--porcelain", "--untracked-files=no") == ""
    assert not (repo / ".git" / "MERGE_HEAD").exists()
    assert "qwen4/conflict" in _git(repo, "branch", "--list", "qwen4/*")


def test_ci_workflow_and_containerfile_install_uv() -> None:
    """C2/C3: ci.yml is valid with expected triggers/steps; Containerfile copies uv/uvx."""
    ci_path = ROOT / ".github" / "workflows" / "ci.yml"
    assert ci_path.exists(), "Missing .github/workflows/ci.yml"
    ci = yaml.safe_load(ci_path.read_text(encoding="utf-8"))

    on = ci.get("on") or ci.get(True)  # PyYAML parses bare 'on' as boolean True
    assert "main" in on["push"]["branches"]
    assert "pull_request" in on

    job = ci["jobs"]["test"]
    assert job["runs-on"] == "ubuntu-latest"
    steps = job["steps"]
    assert any(s.get("uses") == "actions/checkout@v4" for s in steps)
    setup = [s for s in steps if s.get("uses") == "astral-sh/setup-uv@v5"]
    assert setup and setup[0].get("with", {}).get("enable-cache") is True
    runs = " ".join(str(s.get("run", "")) for s in steps)
    assert "uv python install 3.12" in runs
    assert "uv sync --extra dev" in runs
    assert "py_compile" in runs
    assert "pytest -q tests/" in runs

    containerfile = (ROOT / "container" / "Containerfile").read_text(encoding="utf-8")
    assert "COPY --from=ghcr.io/astral-sh/uv:latest" in containerfile
    assert "/uv /uvx /usr/local/bin/" in containerfile


def test_auth_proxy_admin_config_live_hot_reload(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    monkeypatch.setenv("PROXY_API_KEY", "test_secret_key_0123456789_admin")
    sys.path.insert(0, str(ROOT / "colab"))
    import importlib
    import auth_compat_proxy

    auth_compat_proxy = importlib.reload(auth_compat_proxy)
    headers = {"Authorization": "Bearer test_secret_key_0123456789_admin"}

    with TestClient(auth_compat_proxy.app) as client:
        # 1. Unauthenticated requests rejected with 401
        assert client.get("/admin/config").status_code == 401
        assert client.post("/admin/config", json={"idle_timeout_minutes": 45}).status_code == 401

        # 2. GET returns current runtime config
        r_get = client.get("/admin/config", headers=headers)
        assert r_get.status_code == 200
        data = r_get.json()
        assert data["status"] == "ok"
        assert data["config"]["idle_timeout_minutes"] == 0.0

        # 3. POST atomically hot-reloads idle_timeout_minutes & reasoning_effort live
        r_post = client.post(
            "/admin/config",
            headers=headers,
            json={"idle_timeout_minutes": 45, "reasoning_effort": "HIGH"},
        )
        assert r_post.status_code == 200
        body = r_post.json()
        assert set(body["updated"]) == {"idle_timeout_minutes", "reasoning_effort"}
        assert body["config"]["idle_timeout_minutes"] == 45.0
        assert body["config"]["reasoning_effort"] == "high"
        assert auth_compat_proxy.PROXY_IDLE_TIMEOUT_MINUTES == 45.0
        assert auth_compat_proxy.PROXY_REASONING_EFFORT == "high"

        # 4. Invalid payload rejected with 422 and leaves previous live config untouched (atomic)
        r_bad = client.post(
            "/admin/config",
            headers=headers,
            json={"idle_timeout_minutes": -5, "reasoning_effort": "low"},
        )
        assert r_bad.status_code == 422
        assert auth_compat_proxy.PROXY_IDLE_TIMEOUT_MINUTES == 45.0
        assert auth_compat_proxy.PROXY_REASONING_EFFORT == "high"


def test_colab_config_idle_timeout_and_apply_live_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import io
    import json
    import urllib.request
    import colab_config

    env_file = tmp_path / ".env"
    env_file.write_text(
        "COLAB_PROFILE=pro-l4-24gb\n"
        "COLAB_IDLE_TIMEOUT_MINUTES=30\n"
        "COLAB_API_BASE_URL=https://replace-with-your-tunnel.trycloudflare.com\n"
        "COLAB_API_KEY=replace-with-generated-secret-key\n",
        encoding="utf-8",
    )

    cfg_env = colab_config.resolve_config(env_path=env_file)
    assert cfg_env.idle_timeout_minutes == 30
    assert "--idle-timeout 30" in colab_config.build_cli_preview(cfg_env)

    cfg_cli = colab_config.resolve_config(cli_overrides={"idle_timeout_minutes": 60}, env_path=env_file)
    assert cfg_cli.idle_timeout_minutes == 60

    # Placeholder endpoint -> clean offline response without raising
    offline = colab_config.apply_live_config(env_file, cfg_cli)
    assert offline["ok"] is False
    assert offline["live"] is False

    # Configured endpoint + mocked HTTP 200 -> live hot-reload succeeds
    colab_config.upsert_env_vars(
        env_file,
        {
            "COLAB_API_BASE_URL": "https://live-example.trycloudflare.com",
            "COLAB_API_KEY": "qwen4_live_secret_token_0123456789",
        },
    )

    captured: dict[str, str] = {}

    class _FakeResp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def _fake_urlopen(req, timeout=5.0):
        captured["url"] = req.full_url
        captured["body"] = req.data.decode("utf-8")
        return _FakeResp(
            json.dumps(
                {
                    "status": "ok",
                    "updated": ["idle_timeout_minutes", "reasoning_effort"],
                    "config": {"idle_timeout_minutes": 60.0, "reasoning_effort": "low"},
                }
            ).encode("utf-8")
        )

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
    live = colab_config.apply_live_config(env_file, cfg_cli)
    assert live["ok"] is True
    assert live["live"] is True
    assert captured["url"] == "https://live-example.trycloudflare.com/admin/config"
    assert json.loads(captured["body"])["idle_timeout_minutes"] == 60


@pytest.mark.asyncio
async def test_colab_tui_idle_timeout_and_apply_live(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("textual")
    import colab_config
    import colab_tui
    from textual.widgets import Select, Static

    env_file = tmp_path / ".env"
    env_file.write_text(
        "COLAB_PROFILE=pro-l4-24gb\n"
        "COLAB_API_BASE_URL=https://live-example.trycloudflare.com\n"
        "COLAB_API_KEY=qwen4_live_secret_token_0123456789\n",
        encoding="utf-8",
    )

    pushed: list[tuple[int, str]] = []

    def _fake_apply_live(ep: Path, cfg: colab_config.EffectiveColabConfig, timeout: float = 5.0):
        pushed.append((cfg.idle_timeout_minutes, cfg.reasoning_effort))
        return {
            "ok": True,
            "live": True,
            "updated": ["idle_timeout_minutes", "reasoning_effort"],
            "config": {"idle_timeout_minutes": cfg.idle_timeout_minutes, "reasoning_effort": cfg.reasoning_effort},
        }

    monkeypatch.setattr(colab_config, "apply_live_config", _fake_apply_live)

    app = colab_tui.Qwen4ConfigApp(env_path=env_file)
    async with app.run_test(size=(140, 48)) as pilot:
        app.query_one("#sel-idle-timeout", Select).value = 45
        app.query_one("#sel-reasoning", Select).value = "high"
        await pilot.pause()

        await pilot.press("ctrl+a")
        await pilot.pause()

        saved = colab_config.load_env_file(env_file)
        assert saved["COLAB_IDLE_TIMEOUT_MINUTES"] == "45"
        assert saved["COLAB_REASONING_EFFORT"] == "high"
        assert pushed[-1] == (45, "high")
        banner = str(app.query_one("#status-banner", Static).render())
        assert "LIVE" in banner


@pytest.mark.asyncio
async def test_colab_tui_lifecycle_stop_and_reconnect_actions(tmp_path: Path) -> None:
    pytest.importorskip("textual")
    import colab_tui

    env_file = tmp_path / ".env"
    env_file.write_text("COLAB_PROFILE=pro-l4-24gb\n", encoding="utf-8")

    app_stop = colab_tui.Qwen4ConfigApp(env_path=env_file)
    async with app_stop.run_test(size=(140, 48)) as pilot:
        await pilot.press("ctrl+x")
        await pilot.pause()
    assert app_stop.return_value == "stop"

    app_rec = colab_tui.Qwen4ConfigApp(env_path=env_file)
    async with app_rec.run_test(size=(140, 48)) as pilot:
        await pilot.press("ctrl+t")
        await pilot.pause()
    assert app_rec.return_value == "reconnect"


def test_colab_notebook_embeds_idle_timeout_admin_config_and_unassign() -> None:
    import json

    nb_path = ROOT / "colab" / "qwen4_colab_server.ipynb"
    assert nb_path.exists()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    all_src = "\n".join("".join(cell.get("source", [])) for cell in nb.get("cells", []))

    assert "IDLE_TIMEOUT_MINUTES" in all_src
    assert "PROXY_IDLE_TIMEOUT_MINUTES" in all_src
    assert "/admin/config" in all_src
    assert "CLOUDFLARE_TUNNEL_TOKEN" in all_src
    assert "runtime.unassign()" in all_src


def test_resolve_test_execution_plan_host_and_container() -> None:
    assert dispatch.resolve_test_execution_plan("pytest -q") == ("pytest -q", "container")
    assert dispatch.resolve_test_execution_plan("pytest -q", test_on_host=True) == ("pytest -q", "host")
    assert dispatch.resolve_test_execution_plan("", host_test_cmd=".venv/bin/pytest -q") == (
        ".venv/bin/pytest -q",
        "host",
    )
    assert dispatch.resolve_test_execution_plan("") == ("", "container")
    with pytest.raises(ValueError, match="Cannot specify both --test-cmd and --host-test-cmd"):
        dispatch.resolve_test_execution_plan("pytest -q", host_test_cmd=".venv/bin/pytest -q")


def test_dispatch_dry_run_sandbox_override_and_host_test_flags(tmp_path: Path) -> None:
    import subprocess

    env_file = tmp_path / ".env"
    env_file.write_text(
        "COLAB_PROFILE=pro-a100-40gb\n"
        "COLAB_API_BASE_URL=https://example.trycloudflare.com\n"
        "COLAB_API_KEY=qwen4_test_secret_0123456789\n"
        f"WORKSPACE_DIR={tmp_path}\n",
        encoding="utf-8",
    )
    task_text = "Read README.md and verify the documented CLI commands without editing any files."

    # Default sandbox_mode=container passes explicit --settings sandbox override + --host-test-cmd
    cp_container = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "dispatch.py"),
            "--env-file",
            str(env_file),
            "--task-name",
            "dry-container",
            "--host-test-cmd",
            ".venv/bin/pytest -q",
            "--dry-run",
            "--task",
            task_text,
        ],
        text=True,
        capture_output=True,
    )
    assert cp_container.returncode == 0, cp_container.stderr
    assert "Sandbox  : container" in cp_container.stdout
    assert "Test cmd : (host) .venv/bin/pytest -q" in cp_container.stdout
    assert '--settings {"sandbox":{"enabled":false,"failIfUnavailable":false}}' in cp_container.stdout

    # --sandbox-mode bwrap omits the sandbox override
    cp_bwrap = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "dispatch.py"),
            "--env-file",
            str(env_file),
            "--task-name",
            "dry-bwrap",
            "--sandbox-mode",
            "bwrap",
            "--test-cmd",
            "pytest -q",
            "--test-on-host",
            "--dry-run",
            "--task",
            task_text,
        ],
        text=True,
        capture_output=True,
    )
    assert cp_bwrap.returncode == 0, cp_bwrap.stderr
    assert "Sandbox  : bwrap" in cp_bwrap.stdout
    assert "Test cmd : (host) pytest -q" in cp_bwrap.stdout
    assert "--settings" not in cp_bwrap.stdout

    # Conflicting --test-cmd and --host-test-cmd exits with code 2
    cp_conflict = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "dispatch.py"),
            "--env-file",
            str(env_file),
            "--test-cmd",
            "pytest -q",
            "--host-test-cmd",
            ".venv/bin/pytest -q",
            "--dry-run",
            "--task",
            task_text,
        ],
        text=True,
        capture_output=True,
    )
    assert cp_conflict.returncode == 2
    assert "Cannot specify both" in cp_conflict.stderr


def test_parallel_dispatch_forwards_host_test_and_sandbox_options(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import parallel_dispatch  # noqa: E402
    import types

    bad_spec = tmp_path / "conflict.yaml"
    bad_spec.write_text(
        "tasks:\n"
        "  - task_name: bad\n"
        "    test_cmd: pytest -q\n"
        "    host_test_cmd: .venv/bin/pytest -q\n"
        "    task: 'Verify the parser module and run unit tests cleanly.'\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="cannot specify both 'test_cmd' and 'host_test_cmd'"):
        parallel_dispatch.load_batch_spec(bad_spec)

    captured_cmds: list[list[str]] = []

    def _fake_run(cmd: list[str], **_kw):
        captured_cmds.append(cmd)
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(parallel_dispatch.subprocess, "run", _fake_run)

    parallel_dispatch.run_single_task(
        sys.executable,
        tmp_path / ".env",
        {
            "task_name": "t-host-cmd",
            "host_test_cmd": ".venv/bin/pytest -q",
            "task": "Verify tests pass on the host.",
        },
        ".",
        dry_run=True,
    )
    assert "--host-test-cmd" in captured_cmds[-1]
    assert ".venv/bin/pytest -q" in captured_cmds[-1]

    parallel_dispatch.run_single_task(
        sys.executable,
        tmp_path / ".env",
        {
            "task_name": "t-flag",
            "test_cmd": ".venv/bin/ruff check .",
            "task": "Verify lint passes on the host.",
        },
        ".",
        dry_run=True,
        test_on_host=True,
        sandbox_mode="container",
    )
    assert "--test-cmd" in captured_cmds[-1]
    assert "--test-on-host" in captured_cmds[-1]
    assert "--sandbox-mode" in captured_cmds[-1]
    assert "container" in captured_cmds[-1]


def test_render_audit_markdown_includes_runner_and_sandbox_mode() -> None:
    rep = _make_report("Verified.\nREPORT COMPLETE")
    rep["sandbox_mode"] = "container"
    rep["test_execution"] = {
        "ran": True,
        "runner": "host",
        "workdir": "/tmp/project",
        "command": ".venv/bin/pytest -q",
        "exit_code": 0,
        "duration_seconds": 1.25,
        "output_file": "/audit/test_output.txt",
    }
    md = dispatch.render_audit_markdown(rep)
    assert "**Sandbox:** `container`" in md
    assert "**Runner:** `host` (`/tmp/project`)" in md


def test_colab_provision_retries_transient_503_and_stops_on_exhaustion_or_auth(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import types
    import colab_remote  # noqa: E402

    assert colab_remote.is_transient_capacity_error(
        "[colab] Backend returned HTTP 503 while allocating A100. Otherwise, capacity for this runtime may be temporarily unavailable."
    )
    assert not colab_remote.is_transient_capacity_error(
        "ERROR: HTTP 401 Unauthenticated — run OAuth login first."
    )

    # 1. Transient 503 twice, then succeeds on attempt 3
    calls = {"n": 0}
    sleeps: list[float] = []

    def _fake_succeed_third(*_a, **_kw):
        calls["n"] += 1
        if calls["n"] < 3:
            return types.SimpleNamespace(
                returncode=1,
                stdout="",
                stderr="[colab] Backend returned HTTP 503 while allocating A100. capacity for this runtime may be temporarily unavailable.\n",
            )
        return types.SimpleNamespace(returncode=0, stdout="[colab] Created session.\n", stderr="")

    monkeypatch.setattr(colab_remote.subprocess, "run", _fake_succeed_third)
    colab_remote.provision_colab_session(
        "colab", "oauth2", "qwen4-worker", "A100", False,
        retries=4, wait_seconds=15.0, max_wait_seconds=45.0, sleep_fn=sleeps.append,
    )
    assert calls["n"] == 3
    assert sleeps == [15.0, 30.0]

    # 2. Exhausting retries raises SystemExit with capacity message
    sleeps.clear()
    monkeypatch.setattr(
        colab_remote.subprocess,
        "run",
        lambda *_a, **_kw: types.SimpleNamespace(
            returncode=1, stdout="", stderr="[colab] Backend returned HTTP 503 while allocating A100.\n"
        ),
    )
    with pytest.raises(SystemExit, match="capacity remained unavailable after 3 attempt"):
        colab_remote.provision_colab_session(
            "colab", "oauth2", "qwen4-worker", "A100", False,
            retries=3, wait_seconds=20.0, max_wait_seconds=30.0, sleep_fn=sleeps.append,
        )
    assert sleeps == [20.0, 30.0]

    # 3. Non-transient OAuth error fails immediately without sleeping
    sleeps.clear()
    monkeypatch.setattr(
        colab_remote.subprocess,
        "run",
        lambda *_a, **_kw: types.SimpleNamespace(
            returncode=1, stdout="", stderr="OAuth token expired (HTTP 401 Unauthenticated)\n"
        ),
    )
    with pytest.raises(SystemExit, match="Failed to provision Colab GPU session"):
        colab_remote.provision_colab_session(
            "colab", "oauth2", "qwen4-worker", "A100", False,
            retries=5, wait_seconds=20.0, sleep_fn=sleeps.append,
        )
    assert sleeps == []


def test_colab_down_is_idempotent_when_session_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import types

    import colab_remote

    env_file = tmp_path / ".env"
    env_file.write_text("COLAB_PROFILE=pro-a100-40gb\n", encoding="utf-8")
    monkeypatch.setattr(
        colab_remote.colab_config,
        "resolve_config",
        lambda **_kw: types.SimpleNamespace(session="qwen4-worker", idle_timeout_minutes=0),
    )
    monkeypatch.setattr(colab_remote, "find_colab_bin", lambda: "colab")
    monkeypatch.setattr(colab_remote, "stop_guard_daemon", lambda **_kw: False)
    monkeypatch.setattr(colab_remote, "append_session_event", lambda _event: None)

    def _fake_run(cmd, **_kw):
        assert "stop" in cmd
        return types.SimpleNamespace(
            returncode=1,
            stdout="",
            stderr="[colab] Session 'qwen4-worker' not found.\n",
        )

    monkeypatch.setattr(colab_remote.subprocess, "run", _fake_run)
    args = colab_remote.build_parser().parse_args(["--env-file", str(env_file), "down"])
    rc = colab_remote.cmd_down(args)
    out = capsys.readouterr().out
    assert rc == 0
    assert "No active Colab session 'qwen4-worker'; nothing to stop" in out


def test_colab_down_reports_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import types

    import colab_remote

    env_file = tmp_path / ".env"
    env_file.write_text("COLAB_PROFILE=pro-a100-40gb\n", encoding="utf-8")
    monkeypatch.setattr(
        colab_remote.colab_config,
        "resolve_config",
        lambda **_kw: types.SimpleNamespace(session="qwen4-worker", idle_timeout_minutes=0),
    )
    monkeypatch.setattr(colab_remote, "find_colab_bin", lambda: "colab")
    monkeypatch.setattr(colab_remote, "stop_guard_daemon", lambda **_kw: False)
    monkeypatch.setattr(colab_remote, "append_session_event", lambda _event: None)
    monkeypatch.setattr(
        colab_remote.subprocess,
        "run",
        lambda *_a, **_kw: types.SimpleNamespace(returncode=0, stdout="[colab] Session terminated.\n", stderr=""),
    )
    args = colab_remote.build_parser().parse_args(["--env-file", str(env_file), "down"])
    assert colab_remote.cmd_down(args) == 0
    out = capsys.readouterr().out
    assert "stopped; GPU released" in out


def test_session_history_parser_reads_prune_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import colab_remote

    monkeypatch.setenv("QWEN4_COLAB_HISTORY_DIR", str(tmp_path))
    (tmp_path / "qwen4-worker.jsonl").write_text(
        '{"timestamp":"2026-12-13T02:13:40Z","event_type":"session_created"}\n'
        '{"timestamp":"2026-12-13T03:04:54Z","event_type":"session_terminated","reason":"pruned"}\n',
        encoding="utf-8",
    )
    events = colab_remote.read_session_history("qwen4-worker")
    assert [e["event_type"] for e in events] == ["session_created", "session_terminated"]
    assert events[-1]["reason"] == "pruned"
    assert "reason=pruned" in colab_remote.format_history_event(events[-1])


def test_guard_heartbeat_uses_colab_exec_and_reuses_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import types

    import colab_remote

    captured: dict[str, object] = {}

    def _fake_run(cmd, **kw):
        captured["cmd"] = cmd
        captured["input"] = kw.get("input")
        return types.SimpleNamespace(returncode=0, stdout="qwen4 guard heartbeat\n", stderr="")

    monkeypatch.setattr(colab_remote.subprocess, "run", _fake_run)
    result = colab_remote.run_guard_heartbeat("colab", "oauth2", "qwen4-worker")
    assert result["ok"] is True
    assert captured["cmd"][:3] == ["colab", "--auth=oauth2", "exec"]
    assert "-s" in captured["cmd"] and "qwen4-worker" in captured["cmd"]
    assert "qwen4 guard heartbeat" in str(captured["input"])


def test_guard_cycle_stops_gpu_before_heartbeat_when_idle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import time

    import colab_remote

    stopped: list[str] = []
    monkeypatch.setattr(
        colab_remote,
        "_fetch_remote_health",
        lambda _env: {"ok": True, "idle_seconds": 1800.0, "data": {}},
    )
    monkeypatch.setattr(
        colab_remote,
        "stop_colab_session",
        lambda *_a, **_kw: stopped.append("stop") or {"ok": True, "rc": 0, "output": "terminated", "not_found": False},
    )
    monkeypatch.setattr(colab_remote, "append_session_event", lambda _event: None)
    monkeypatch.setattr(colab_remote, "append_guard_log", lambda _message: None)
    monkeypatch.setattr(
        colab_remote,
        "run_guard_heartbeat",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("heartbeat must not run after idle stop")),
    )
    record = colab_remote.guard_cycle(
        "qwen4-worker",
        "oauth2",
        colab_bin="colab",
        env={"COLAB_API_BASE_URL": "https://example.trycloudflare.com", "COLAB_API_KEY": "x" * 24},
        idle_timeout_minutes=25,
        max_hours=12,
        started_at=time.monotonic(),
    )
    assert record["action"] == "idle_stop"
    assert stopped == ["stop"]


def test_guard_cycle_sends_heartbeat_when_not_idle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import time

    import colab_remote

    monkeypatch.setattr(
        colab_remote,
        "_fetch_remote_health",
        lambda _env: {"ok": True, "idle_seconds": 60.0, "data": {}},
    )
    monkeypatch.setattr(
        colab_remote,
        "run_guard_heartbeat",
        lambda *_a, **_kw: {"ok": True, "rc": 0, "output": "heartbeat", "session_gone": False},
    )
    monkeypatch.setattr(colab_remote, "append_session_event", lambda _event: None)
    monkeypatch.setattr(colab_remote, "append_guard_log", lambda _message: None)
    record = colab_remote.guard_cycle(
        "qwen4-worker",
        "oauth2",
        colab_bin="colab",
        env={"COLAB_API_BASE_URL": "https://example.trycloudflare.com", "COLAB_API_KEY": "x" * 24},
        idle_timeout_minutes=25,
        max_hours=12,
        started_at=time.monotonic(),
    )
    assert record["action"] == "heartbeat_ok"


def test_guard_cli_parser_accepts_daemon_and_status(tmp_path: Path) -> None:
    import colab_remote

    parser = colab_remote.build_parser()
    daemon = parser.parse_args(
        [
            "--env-file",
            str(tmp_path / ".env"),
            "guard",
            "--daemon",
            "--interval",
            "60",
            "--idle-timeout",
            "20",
            "--max-hours",
            "2",
        ]
    )
    assert daemon.command == "guard" and daemon.daemon is True
    assert daemon.interval == 60 and daemon.idle_timeout == 20 and daemon.max_hours == 2

    status = parser.parse_args(["--env-file", str(tmp_path / ".env"), "guard", "--status"])
    assert status.command == "guard" and status.status is True


def test_env_writes_are_logged_with_source_and_secrets_redacted(tmp_path: Path) -> None:
    import json

    import colab_config

    env_file = tmp_path / ".env"
    env_file.write_text(
        "COLAB_IDLE_TIMEOUT_MINUTES=45\n"
        "COLAB_API_KEY=qwen4_old_secret_0123456789\n",
        encoding="utf-8",
    )
    colab_config.upsert_env_vars(
        env_file,
        {"COLAB_IDLE_TIMEOUT_MINUTES": "0", "COLAB_API_KEY": "qwen4_new_secret_0123456789"},
        source="config-set",
    )
    log_path = tmp_path / "logs" / "config_changes.jsonl"
    assert log_path.exists()
    record = json.loads(log_path.read_text(encoding="utf-8").splitlines()[-1])
    assert record["source"] == "config-set"
    assert record["changes"]["COLAB_IDLE_TIMEOUT_MINUTES"] == {"old": "45", "new": "0"}
    assert record["changes"]["COLAB_API_KEY"] == {"old": "<redacted>", "new": "<redacted>"}
    assert "qwen4_old_secret" not in log_path.read_text(encoding="utf-8")
    assert "qwen4_new_secret" not in log_path.read_text(encoding="utf-8")


def test_session_history_never_exposes_execution_code_or_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import colab_remote

    monkeypatch.setenv("QWEN4_COLAB_HISTORY_DIR", str(tmp_path))
    (tmp_path / "qwen4-worker.jsonl").write_text(
        '{"timestamp":"2026-12-13T02:21:28Z","event_type":"execution",'
        '"code":"import os\\nos.environ[\'COLAB_API_KEY\'] = \'qwen4_super_secret_key\'"}\n',
        encoding="utf-8",
    )
    events = colab_remote.read_session_history("qwen4-worker")
    assert events[0]["event_type"] == "execution"
    assert "qwen4_super_secret_key" not in str(events)
    assert "code" not in events[0]


def test_worker_health_retry_succeeds_after_transient_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import types

    import colab_remote

    calls = {"n": 0}

    def _fake_run(*_a, **_kw):
        calls["n"] += 1
        if calls["n"] < 3:
            return types.SimpleNamespace(returncode=1, stdout="FAIL: HTTP 000000\n", stderr="")
        return types.SimpleNamespace(returncode=0, stdout="PASS: Host -> Colab /health HTTP 200\n", stderr="")

    monkeypatch.setattr(colab_remote.subprocess, "run", _fake_run)
    monkeypatch.setattr(colab_remote.time, "sleep", lambda _seconds: None)
    ok, output = colab_remote.run_worker_health_with_retry(attempts=4, delay=0, flush_dns=False)
    assert ok is True
    assert calls["n"] == 3
    assert "HTTP 200" in output


def test_worker_health_retry_returns_clear_failure_without_raising(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import types

    import colab_remote

    calls = {"n": 0}

    def _fake_run(*_a, **_kw):
        calls["n"] += 1
        return types.SimpleNamespace(returncode=1, stdout="FAIL: HTTP 000000\n", stderr="")

    monkeypatch.setattr(colab_remote.subprocess, "run", _fake_run)
    monkeypatch.setattr(colab_remote.time, "sleep", lambda _seconds: None)
    ok, output = colab_remote.run_worker_health_with_retry(attempts=3, delay=0, flush_dns=False)
    assert ok is False
    assert calls["n"] == 3
    assert "HTTP 000000" in output

    colab_remote.print_health_failure_hint("qwen4-worker")
    err = capsys.readouterr().err
    assert "resolvectl flush-caches" in err
    assert "qwen4-worker reconnect" in err
    assert "remains alive" in err


def test_guard_idle_timeout_reloads_from_env_with_cli_override() -> None:
    import colab_remote

    assert colab_remote.resolve_guard_idle_timeout({"COLAB_IDLE_TIMEOUT_MINUTES": "60"}, 30) == 60
    assert colab_remote.resolve_guard_idle_timeout({"COLAB_IDLE_TIMEOUT_MINUTES": "0"}, 30) == 0
    assert colab_remote.resolve_guard_idle_timeout({}, 30) == 30
    assert colab_remote.resolve_guard_idle_timeout({"COLAB_IDLE_TIMEOUT_MINUTES": "bad"}, 30) == 30
    # Explicit CLI --idle-timeout always wins over later .env edits.
    assert (
        colab_remote.resolve_guard_idle_timeout(
            {"COLAB_IDLE_TIMEOUT_MINUTES": "60"}, 30, explicit_minutes=45
        )
        == 45
    )


def test_guard_daemon_command_omits_idle_timeout_unless_explicit(tmp_path: Path) -> None:
    import colab_remote

    implicit = colab_remote.build_guard_daemon_command(
        tmp_path / ".env",
        "qwen4-worker",
        "oauth2",
        interval=600,
        idle_timeout=30,
        max_hours=12,
        idle_timeout_explicit=False,
    )
    assert "--idle-timeout" not in implicit
    assert "--interval" in implicit and "600" in implicit

    explicit = colab_remote.build_guard_daemon_command(
        tmp_path / ".env",
        "qwen4-worker",
        "oauth2",
        interval=600,
        idle_timeout=45,
        max_hours=12,
        idle_timeout_explicit=True,
    )
    idx = explicit.index("--idle-timeout")
    assert explicit[idx + 1] == "45"


def test_watch_multi_run_discovery_and_colored_agent_prefix(tmp_path: Path) -> None:
    import os
    import watch

    audit_root = tmp_path / "audit_logs"
    active = audit_root / "20261213T000000Z_task-alpha_aaaa"
    active.mkdir(parents=True)
    (active / "transcript.jsonl").write_text("{}\n", encoding="utf-8")

    completed = audit_root / "20261213T000100Z_task-beta_bbbb"
    completed.mkdir()
    (completed / "transcript.jsonl").write_text("{}\n", encoding="utf-8")
    (completed / "audit_report.json").write_text("{}", encoding="utf-8")

    old = audit_root / "20261213T000200Z_task-gamma_cccc"
    old.mkdir()
    (old / "transcript.jsonl").write_text("{}\n", encoding="utf-8")
    old_ts = 1_700_000_000
    os.utime(old / "transcript.jsonl", (old_ts, old_ts))

    runs = watch.discover_active_runs(audit_root, window_seconds=900)
    assert [run_id for run_id, _path in runs] == [active.name]

    event = (
        '{"type":"assistant","message":{"content":[{"type":"tool_use",'
        '"name":"Edit","input":{"file_path":"sandbox/a.py"}}]}}'
    )
    colored = watch.format_stream_event(event, run_id=active.name, color=True)
    assert colored and "\x1b[" in colored[0]
    assert "EDIT" in colored[0]
    assert watch.run_short_label(active.name) == "task-alpha:aaaa"

    plain = watch.format_stream_event(event, run_id=active.name, color=False)
    assert plain and "\x1b[" not in plain[0]
    assert plain[0].startswith("[task-alpha:aaaa]")


def test_watch_color_mode_resolution(monkeypatch: pytest.MonkeyPatch) -> None:
    import watch

    assert watch._resolve_color("always") is True
    assert watch._resolve_color("never") is False
    monkeypatch.setenv("NO_COLOR", "1")
    assert watch._resolve_color("auto") is False


def test_health_retry_flushes_dns_cache_once(monkeypatch: pytest.MonkeyPatch) -> None:
    import types

    import colab_remote

    health_calls = {"n": 0}
    flush_calls: list[list[str]] = []

    def _fake_run(cmd, **_kw):
        if cmd and cmd[0] == "resolvectl":
            flush_calls.append(cmd)
            return types.SimpleNamespace(returncode=0, stdout="", stderr="")
        health_calls["n"] += 1
        if health_calls["n"] < 3:
            return types.SimpleNamespace(returncode=1, stdout="FAIL: HTTP 000000\n", stderr="")
        return types.SimpleNamespace(returncode=0, stdout="PASS: HTTP 200\n", stderr="")

    monkeypatch.setattr(colab_remote.subprocess, "run", _fake_run)
    monkeypatch.setattr(colab_remote.shutil, "which", lambda name: "/usr/bin/resolvectl" if name == "resolvectl" else None)
    monkeypatch.setattr(colab_remote.time, "sleep", lambda _seconds: None)
    monkeypatch.delenv("QWEN4_DISABLE_DNS_FLUSH", raising=False)

    ok, output = colab_remote.run_worker_health_with_retry(attempts=4, delay=0)
    assert ok is True
    assert "HTTP 200" in output
    assert flush_calls == [["resolvectl", "flush-caches"]]


@pytest.mark.asyncio
async def test_colab_tui_guard_switch_persists_and_launches_with_guard(tmp_path: Path) -> None:
    pytest.importorskip("textual")
    import colab_config
    import colab_tui
    from textual.widgets import Switch

    env_file = tmp_path / ".env"
    env_file.write_text(
        "COLAB_PROFILE=pro-l4-24gb\n"
        "COLAB_API_KEY=qwen4_tui_guard_secret_123456\n",
        encoding="utf-8",
    )

    app = colab_tui.Qwen4ConfigApp(env_path=env_file)
    async with app.run_test(size=(120, 44)) as pilot:
        await pilot.pause()
        guard = app.query_one("#sw-guard", Switch)
        assert guard.value is True  # default when .env has no key

        guard.value = False
        await pilot.pause()
        await pilot.press("ctrl+s")
        await pilot.pause()
        assert colab_config.load_env_file(env_file)["COLAB_GUARD_ENABLED"] == "0"

        guard.value = True
        await pilot.pause()
        await pilot.press("ctrl+u")
        await pilot.pause()

    assert app.return_value == "launch"
    assert app._launch_guard is True
    assert colab_config.load_env_file(env_file)["COLAB_GUARD_ENABLED"] == "1"


@pytest.mark.asyncio
async def test_qwen_tui_keyboard_sections_editor_and_save(tmp_path: Path) -> None:
    pytest.importorskip("textual")
    import colab_config
    import qwen_tui
    from textual.widgets import Select

    env_file = tmp_path / ".env"
    env_file.write_text(
        "COLAB_PROFILE=pro-l4-24gb\n"
        "COLAB_API_KEY=qwen4_tui_keyboard_secret_123456\n",
        encoding="utf-8",
    )

    app = qwen_tui.QwenTuiApp(env_path=env_file)
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        assert len(app.query_one("#sections").children) == 6
        assert "pro-l4-24gb" in str(app.query_one("#status").render())

        await pilot.press("j")
        await pilot.pause()
        assert app.query_one("#sections").index == 1

        await pilot.press("enter")
        await pilot.pause()
        assert isinstance(app.screen, qwen_tui.EditorScreen)
        app.screen.query_one("#ed-quant", Select).value = "UD-Q3_K_XL"
        await pilot.pause()
        await pilot.press("ctrl+s")
        await pilot.pause()

        assert app.cfg.quant == "UD-Q3_K_XL"
        assert app.dirty is True
        await pilot.press("s")
        await pilot.pause()
        assert colab_config.load_env_file(env_file)["COLAB_QUANT"] == "UD-Q3_K_XL"

        await pilot.press("q")
        await pilot.pause()

    assert app.return_value is None


@pytest.mark.asyncio
async def test_qwen_tui_profile_editor_and_guard_launch_confirmation(tmp_path: Path) -> None:
    pytest.importorskip("textual")
    import colab_config
    import qwen_tui
    from textual.widgets import Select

    env_file = tmp_path / ".env"
    env_file.write_text(
        "COLAB_PROFILE=pro-l4-24gb\n"
        "COLAB_API_KEY=qwen4_tui_profile_secret_123456\n",
        encoding="utf-8",
    )

    app = qwen_tui.QwenTuiApp(env_path=env_file)
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()
        assert isinstance(app.screen, qwen_tui.EditorScreen)
        app.screen.query_one("#ed-profile", Select).value = "pro-a100-40gb"
        await pilot.pause()
        assert app.screen.query_one("#ed-gpu", Select).value == "A100-40GB"
        await pilot.press("ctrl+s")
        await pilot.pause()

        assert app.cfg.profile == "pro-a100-40gb"
        assert app.cfg.gpu == "A100"
        assert app.cfg.quant == "UD-Q6_K_XL"

        await pilot.press("g")
        await pilot.pause()
        assert app.guard_enabled is False
        assert colab_config.load_env_file(env_file)["COLAB_GUARD_ENABLED"] == "0"

        await pilot.press("u")
        await pilot.pause()
        assert isinstance(app.screen, qwen_tui.ConfirmScreen)
        await pilot.press("n")
        await pilot.pause()
        assert app.return_value is None

        await pilot.press("u")
        await pilot.pause()
        await pilot.press("y")
        await pilot.pause()

    assert app.return_value == "launch"
    assert app.launch_guard is False


@pytest.mark.asyncio
async def test_qwen_tui_help_and_down_confirmation(tmp_path: Path) -> None:
    pytest.importorskip("textual")
    import qwen_tui

    env_file = tmp_path / ".env"
    env_file.write_text(
        "COLAB_PROFILE=pro-l4-24gb\n"
        "COLAB_API_KEY=qwen4_tui_help_secret_123456\n",
        encoding="utf-8",
    )

    app = qwen_tui.QwenTuiApp(env_path=env_file)
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        await pilot.press("question_mark")
        await pilot.pause()
        assert isinstance(app.screen, qwen_tui.HelpScreen)
        await pilot.press("escape")
        await pilot.pause()
        assert type(app.screen).__name__ == "Screen"

        await pilot.press("d")
        await pilot.pause()
        assert isinstance(app.screen, qwen_tui.ConfirmScreen)
        await pilot.press("y")
        await pilot.pause()

    assert app.return_value == "stop"


def test_auth_proxy_injects_live_reasoning_effort_per_request(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("fastapi")
    import auth_compat_proxy

    monkeypatch.setattr(auth_compat_proxy, "PROXY_REASONING_EFFORT", "high")
    payload = {
        "model": "claude-sonnet-4",
        "messages": [{"role": "user", "content": "hi"}],
        "chat_template_kwargs": {"custom": "keep-me"},
    }
    out = auth_compat_proxy._normalize_anthropic_payload(payload)
    assert out["chat_template_kwargs"]["reasoning_effort"] == "high"
    assert out["chat_template_kwargs"]["custom"] == "keep-me"

    # Live changes take effect on the next request without a restart.
    monkeypatch.setattr(auth_compat_proxy, "PROXY_REASONING_EFFORT", "xhigh")
    assert auth_compat_proxy._normalize_anthropic_payload(payload)["chat_template_kwargs"]["reasoning_effort"] == "xhigh"

    # auto must not force an effort; off must not inject the Qwen4-500-prone value.
    monkeypatch.setattr(auth_compat_proxy, "PROXY_REASONING_EFFORT", "auto")
    assert "chat_template_kwargs" not in auth_compat_proxy._normalize_anthropic_payload(
        {"messages": [{"role": "user", "content": "hi"}]}
    )
    monkeypatch.setattr(auth_compat_proxy, "PROXY_REASONING_EFFORT", "off")
    off_payload = {"messages": [], "thinking": {"type": "enabled"}, "chat_template_kwargs": {"custom": "keep"}}
    off_out = auth_compat_proxy._normalize_anthropic_payload(off_payload)
    assert "thinking" not in off_out
    assert "reasoning_effort" not in off_out["chat_template_kwargs"]


def test_workspace_registry_isolated_containers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import workspaces

    registry = tmp_path / "workspaces.json"
    monkeypatch.setenv("QWEN4_WORKSPACES_FILE", str(registry))
    alpha = tmp_path / "alpha"
    beta = tmp_path / "beta"
    alpha.mkdir()
    beta.mkdir()

    a = workspaces.add("alpha", alpha)
    b = workspaces.add("beta", beta)
    assert a["container"] == "qwen4-claude-worker-alpha"
    assert b["container"] == "qwen4-claude-worker-beta"
    assert a["container"] != b["container"]

    assert workspaces.resolve("alpha")["path"] == str(alpha.resolve())
    rows = {row["name"]: row for row in workspaces.list_entries()}
    assert rows["alpha"]["container"] == "qwen4-claude-worker-alpha"
    assert rows["beta"]["path"] == str(beta.resolve())

    removed = workspaces.remove("alpha")
    assert removed and removed["name"] == "alpha"
    with pytest.raises(KeyError, match="Unknown workspace"):
        workspaces.resolve("alpha")


def test_dispatch_workspace_dry_run_targets_dedicated_container(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess
    import sys

    import workspaces

    registry = tmp_path / "workspaces.json"
    workspace = tmp_path / "alpha"
    workspace.mkdir()
    monkeypatch.setenv("QWEN4_WORKSPACES_FILE", str(registry))
    workspaces.add("alpha", workspace)

    env_file = tmp_path / ".env"
    env_file.write_text("COLAB_PROFILE=pro-l4-24gb\n", encoding="utf-8")
    env = os.environ.copy()
    env["QWEN4_WORKSPACES_FILE"] = str(registry)
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "dispatch.py"),
            "--env-file",
            str(env_file),
            "--workspace",
            "alpha",
            "--task-name",
            "ws-smoke",
            "--dry-run",
            "--task",
            "Create sandbox/ws_smoke.py with a hello function and add a pytest test.",
        ],
        text=True,
        capture_output=True,
        env=env,
    )
    assert proc.returncode == 0, proc.stderr
    assert "qwen4-claude-worker-alpha" in proc.stdout
    assert "workspace" in proc.stdout.lower()


def test_parallel_dispatch_forwards_workspace_to_single_task(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import types

    import parallel_dispatch

    captured: dict[str, object] = {}

    def _fake_run(cmd, **_kw):
        captured["cmd"] = cmd
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(parallel_dispatch.subprocess, "run", _fake_run)
    result = parallel_dispatch.run_single_task(
        "python",
        tmp_path / ".env",
        {"task_name": "ws-smoke", "task": "Do a scoped task."},
        ".",
        True,
        workspace="alpha",
    )
    assert result["workspace"] == "alpha"
    assert "--workspace" in captured["cmd"]
    assert "alpha" in captured["cmd"]


def test_workspace_auto_registration_reuses_the_same_worktree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess

    import workspaces

    registry = tmp_path / "workspaces.json"
    monkeypatch.setenv("QWEN4_WORKSPACES_FILE", str(registry))
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "checkout", "-q", "-b", "agent-feature"], check=True)

    first = workspaces.ensure_for_path(repo, registry=registry)
    (repo / "subdir").mkdir()
    second = workspaces.ensure_for_path(repo / "subdir", registry=registry)
    assert first["name"] == second["name"]
    assert first["path"] == str(repo.resolve())
    assert first["container"].startswith("qwen4-claude-worker-auto-")


def test_dispatch_default_is_isolated_auto_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess
    import sys

    registry = tmp_path / "workspaces.json"
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    env_file = tmp_path / ".env"
    env_file.write_text("COLAB_PROFILE=pro-l4-24gb\n", encoding="utf-8")
    env = os.environ.copy()
    env["QWEN4_WORKSPACES_FILE"] = str(registry)
    env.pop("WORKER_MAX_OUTPUT_TOKENS", None)
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "dispatch.py"),
            "--env-file",
            str(env_file),
            "--task-name",
            "auto-smoke",
            "--dry-run",
            "--task",
            "Create sandbox/auto_smoke.py with a hello function and add a pytest test.",
        ],
        cwd=str(repo),
        text=True,
        capture_output=True,
        env=env,
    )
    assert proc.returncode == 0, proc.stderr
    assert "qwen4-claude-worker-auto-" in proc.stdout
    assert "CLAUDE_CODE_MAX_OUTPUT_TOKENS=16384" in proc.stdout
    assert "File writes:" in proc.stdout
    assert "150 lines" in proc.stdout


def test_parallel_default_auto_workspace_dry_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess
    import sys

    registry = tmp_path / "workspaces.json"
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    spec = tmp_path / "batch.yaml"
    spec.write_text(
        "tasks:\n"
        "  - task_name: auto-par\n"
        "    task: \"Create sandbox/auto_par.py with a hello function and add a pytest test.\"\n",
        encoding="utf-8",
    )
    env_file = tmp_path / ".env"
    env_file.write_text("COLAB_PROFILE=pro-l4-24gb\n", encoding="utf-8")
    env = os.environ.copy()
    env["QWEN4_WORKSPACES_FILE"] = str(registry)
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "parallel_dispatch.py"),
            "--env-file",
            str(env_file),
            "--spec",
            str(spec),
            "--dry-run",
            "--max-workers",
            "1",
        ],
        cwd=str(repo),
        text=True,
        capture_output=True,
        env=env,
    )
    assert proc.returncode == 0, proc.stderr
    assert "workspace=auto-" in proc.stdout


def test_auth_proxy_openai_chat_completions_parity_and_image_overflow_prune(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json

    import httpx
    from fastapi.testclient import TestClient

    monkeypatch.setenv("PROXY_API_KEY", "test_secret_key_for_proxy_123456")
    monkeypatch.setenv("UPSTREAM_API_KEY", "test_secret_key_for_proxy_123456")
    monkeypatch.setenv("SERVED_MODEL_NAME", "qwen4-35b-a3b")
    monkeypatch.setenv("PROXY_REASONING_EFFORT", "low")
    monkeypatch.setenv("PROXY_MAX_OUTPUT_TOKENS", "4096")
    monkeypatch.setenv("PROXY_VISION_ENABLED", "1")
    monkeypatch.setenv("PROXY_MMPROJ_OFFLOAD", "0")

    import importlib

    sys.path.insert(0, str(ROOT / "colab"))
    import auth_compat_proxy

    importlib.reload(auth_compat_proxy)

    seen_bodies: list[dict] = []

    def _mock_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if request.url.path == "/v1/chat/completions":
            body = json.loads(request.content.decode("utf-8"))
            seen_bodies.append(body)
            # First call simulates context overflow due to old base64 screenshot
            if len(seen_bodies) == 1:
                return httpx.Response(
                    400,
                    json={"error": {"message": "request exceeds the available context size"}},
                )
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl-1",
                    "object": "chat.completion",
                    "model": body["model"],
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                },
            )
        return httpx.Response(404)

    mock_client = httpx.AsyncClient(
        base_url="http://127.0.0.1:18081",
        transport=httpx.MockTransport(_mock_handler),
    )

    auth_headers = {"Authorization": "Bearer test_secret_key_for_proxy_123456"}
    with TestClient(auth_compat_proxy.app) as tc:
        auth_compat_proxy._client = mock_client

        # Unauthenticated rejected
        r401 = tc.post("/v1/chat/completions", json={"model": "any", "messages": []})
        assert r401.status_code == 401

        # /health reports vision metadata
        rh = tc.get("/health", headers=auth_headers)
        assert rh.status_code == 200
        hdata = rh.json()
        assert hdata["vision_enabled"] is True
        assert hdata["mmproj_offload"] is False

        # Build payload with old base64 screenshot + oversized tool result + recent turns
        big_b64 = "A" * 50000
        messages = [
            {"role": "system", "content": "You are Qwen4."},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Old screenshot"},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{big_b64}"}},
                ],
            },
            {"role": "tool", "content": "X" * 5000},
            *[
                {"role": "user" if i % 2 == 0 else "assistant", "content": f"recent turn {i}"}
                for i in range(6)
            ],
        ]
        r200 = tc.post(
            "/v1/chat/completions",
            headers=auth_headers,
            json={"model": "alias-name", "max_tokens": 99999, "messages": messages},
        )
        assert r200.status_code == 200
        assert len(seen_bodies) == 2

        # First call normalized model, capped max_tokens, injected live reasoning_effort
        first = seen_bodies[0]
        assert first["model"] == "qwen4-35b-a3b"
        assert first["max_tokens"] == 4096
        assert first["chat_template_kwargs"]["reasoning_effort"] == "low"

        # Second call pruned the old base64 image & old bulky tool output
        second = seen_bodies[1]
        old_user_blocks = second["messages"][1]["content"]
        assert all(b.get("type") == "text" for b in old_user_blocks)
        assert any("earlier image omitted" in b.get("text", "") for b in old_user_blocks)
        assert len(second["messages"][2]["content"]) < 2000

    # Also verify Anthropic-format image block pruning directly
    anth_payload = {
        "messages": [
            {"role": "user", "content": "initial task"},
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "t1",
                        "content": [
                            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "B" * 20000}}
                        ],
                    }
                ],
            },
            *[{"role": "assistant" if i % 2 == 0 else "user", "content": f"m{i}"} for i in range(6)],
        ]
    }
    pruned_anth, reclaimed_anth = auth_compat_proxy._prune_payload_for_context_overflow(
        anth_payload, keep_recent=6, max_tool_result_chars=1200, aggressive=False
    )
    assert reclaimed_anth > 15000
    inner = pruned_anth["messages"][1]["content"][0]["content"]
    assert inner[0]["type"] == "text"
    assert "earlier image omitted" in inner[0]["text"]


def test_colab_vision_config_vram_autofix_and_llama_cmd(tmp_path: Path) -> None:
    import colab_config

    sys.path.insert(0, str(ROOT / "colab"))
    import launch_server

    # L4 with vision=True defaults to CPU mmproj (--no-mmproj-offload) -> 0 VRAM overhead
    l4_text = colab_config.resolve_config(cli_overrides={"profile": "pro-l4-24gb", "vision": False}, env_dict={})
    l4_vis = colab_config.resolve_config(cli_overrides={"profile": "pro-l4-24gb", "vision": True}, env_dict={})
    assert l4_vis.vision is True
    assert l4_vis.mmproj_offload is False
    est_text = colab_config.estimate_vram_and_speed(l4_text)
    est_vis_cpu = colab_config.estimate_vram_and_speed(l4_vis)
    assert est_vis_cpu["estimated_vram_gb"] == est_text["estimated_vram_gb"]
    assert est_vis_cpu["status"] in ("SAFE", "TIGHT")

    # Forcing GPU offload on L4 adds VRAM and auto_fix_config repairs it back to CPU
    l4_vis_gpu = colab_config.resolve_config(
        cli_overrides={"profile": "pro-l4-24gb", "vision": True, "mmproj_offload": True},
        env_dict={},
    )
    est_vis_gpu = colab_config.estimate_vram_and_speed(l4_vis_gpu)
    assert est_vis_gpu["estimated_vram_gb"] > est_vis_cpu["estimated_vram_gb"]
    fixed_l4, fixes = colab_config.auto_fix_config(l4_vis_gpu)
    assert fixed_l4.mmproj_offload is False
    assert any("mmproj" in f.lower() for f in fixes)

    # A100 40GB defaults to mmproj_offload=True and stays SAFE
    a100_vis = colab_config.resolve_config(cli_overrides={"profile": "pro-a100-40gb", "vision": True}, env_dict={})
    assert a100_vis.mmproj_offload is True
    assert colab_config.estimate_vram_and_speed(a100_vis)["status"] == "SAFE"

    # CLI preview includes --vision
    preview = colab_config.build_cli_preview(l4_vis)
    assert "--vision" in preview

    # launch_server.build_llama_server_cmd emits --mmproj and respects mmproj_offload
    cfg_raw = colab_config.load_profiles()
    cmd_cpu = launch_server.build_llama_server_cmd(
        Path("/bin/llama-server"),
        Path("/models/m.gguf"),
        cfg_raw["profiles"]["pro-l4-24gb"],
        cfg_raw["defaults"],
        "secret",
        mmproj_path=Path("/models/mmproj-F16.gguf"),
        mmproj_offload=False,
    )
    assert "--mmproj" in cmd_cpu and "/models/mmproj-F16.gguf" in cmd_cpu
    assert "--no-mmproj-offload" in cmd_cpu

    cmd_gpu = launch_server.build_llama_server_cmd(
        Path("/bin/llama-server"),
        Path("/models/m.gguf"),
        cfg_raw["profiles"]["pro-a100-40gb"],
        cfg_raw["defaults"],
        "secret",
        mmproj_path=Path("/models/mmproj-F16.gguf"),
        mmproj_offload=True,
    )
    assert "--mmproj" in cmd_gpu
    assert "--no-mmproj-offload" not in cmd_gpu


def test_local_bridge_hot_reloads_env_and_redacts_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import httpx
    from fastapi.testclient import TestClient

    import local_bridge

    env_file = tmp_path / ".env"
    env_file.write_text("COLAB_API_BASE_URL=https://replace-with-your-tunnel.trycloudflare.com\n", encoding="utf-8")

    # Refuse non-loopback bind host
    monkeypatch.setenv("LOCAL_BRIDGE_HOST", "0.0.0.0")
    with pytest.raises(ValueError, match="non-loopback"):
        local_bridge.resolve_bridge_endpoint(env_file)
    monkeypatch.delenv("LOCAL_BRIDGE_HOST", raising=False)

    forwarded: list[tuple[str, str]] = []

    def _upstream_mock(request: httpx.Request) -> httpx.Response:
        forwarded.append((str(request.url), request.headers.get("authorization", "")))
        if request.url.path == "/v1/chat/completions":
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\ndata: [DONE]\n\n',
            )
        return httpx.Response(200, json={"object": "list", "data": [{"id": "qwen4-35b-a3b"}]})

    app = local_bridge.create_bridge_app(
        env_file,
        bridge_url="http://127.0.0.1:4141",
        transport=httpx.MockTransport(_upstream_mock),
    )

    with TestClient(app) as tc:
        # Unconfigured state -> 503 + status shows unconfigured
        st0 = tc.get("/bridge/status")
        assert st0.status_code == 200
        assert st0.json()["upstream_configured"] is False
        assert tc.get("/v1/models").status_code == 503

        # Write tunnel #1 to .env -> hot-reloads immediately, injects Bearer key, never leaks key
        key1 = "qwen4_super_secret_key_alpha_123456"
        env_file.write_text(
            f"COLAB_API_BASE_URL=https://tunnel-one.trycloudflare.com\n"
            f"COLAB_API_KEY={key1}\n"
            f"COLAB_SERVED_MODEL=qwen4-35b-a3b\n",
            encoding="utf-8",
        )
        st1 = tc.get("/bridge/status")
        assert st1.status_code == 200
        assert st1.json()["upstream_configured"] is True
        assert st1.json()["upstream_base_url"] == "https://tunnel-one.trycloudflare.com"
        assert key1 not in st1.text

        rm1 = tc.post("/v1/chat/completions", json={"model": "qwen4-35b-a3b", "stream": True, "messages": []})
        assert rm1.status_code == 200
        assert "data: [DONE]" in rm1.text
        assert forwarded[-1] == ("https://tunnel-one.trycloudflare.com/v1/chat/completions", f"Bearer {key1}")

        # Rotate tunnel #2 in .env (force size/mtime change) -> routes immediately without restart
        key2 = "qwen4_super_secret_key_beta_987654321"
        env_file.write_text(
            f"COLAB_API_BASE_URL=https://tunnel-two-rotated.trycloudflare.com\n"
            f"COLAB_API_KEY={key2}\n"
            f"COLAB_SERVED_MODEL=qwen4-35b-a3b\n",
            encoding="utf-8",
        )
        rm2 = tc.get("/v1/models")
        assert rm2.status_code == 200
        assert forwarded[-1] == ("https://tunnel-two-rotated.trycloudflare.com/v1/models", f"Bearer {key2}")


def test_opencode_setup_merge_protocols_and_remove() -> None:
    import opencode_setup

    existing = {
        "$schema": "https://opencode.ai/config.json",
        "instructions": ["AGENTS.md"],
        "mcp": {"servers": {"rea": {"type": "local", "command": ["rea", "mcp"]}}},
    }

    overlay_both = opencode_setup.build_opencode_overlay(
        bridge_url="http://127.0.0.1:4141",
        served_model="qwen4-35b-a3b",
        protocol="both",
        ctx_size=131072,
        include_playwright=True,
        read_only_agent=True,
    )
    merged = opencode_setup.merge_opencode_config(existing, overlay_both)

    # Preserves existing keys & MCP servers
    assert merged["instructions"] == ["AGENTS.md"]
    assert "rea" in merged["mcp"]["servers"]
    assert merged["mcp"]["servers"]["playwright"]["codemode"] is False

    # Adds both OpenAI and Anthropic providers pointing to the local bridge
    assert merged["providers"]["qwen4"]["package"] == "@opencode/ai/providers/openai-compatible"
    assert merged["providers"]["qwen4"]["settings"]["baseURL"] == "http://127.0.0.1:4141/v1"
    assert "image" in merged["providers"]["qwen4"]["models"]["qwen4-35b-a3b"]["capabilities"]["input"]
    assert merged["providers"]["qwen4-anthropic"]["package"] == "@opencode/ai/providers/anthropic-compatible"
    assert merged["providers"]["qwen4-anthropic"]["settings"]["baseURL"] == "http://127.0.0.1:4141"
    assert merged["agents"]["qwen-worker"]["permission"]["edit"] == "deny"

    # Remove strips only qwen4/qwen4-anthropic/qwen-worker
    cleaned, removed = opencode_setup.remove_qwen4_from_config(merged)
    assert set(removed) == {"providers.qwen4", "providers.qwen4-anthropic", "agents.qwen-worker"}
    assert "providers" not in cleaned
    assert "agents" not in cleaned
    assert "rea" in cleaned["mcp"]["servers"]
    assert "playwright" in cleaned["mcp"]["servers"]


def test_dispatch_opencode_harness_dry_run_telemetry_and_watch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json
    import subprocess
    import types

    import dispatch
    import parallel_dispatch
    import watch

    # 1. Dry-run with --harness opencode
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    env_file = tmp_path / ".env"
    env_file.write_text("COLAB_PROFILE=pro-l4-24gb\n", encoding="utf-8")
    env = os.environ.copy()
    env["QWEN4_WORKSPACES_FILE"] = str(tmp_path / "workspaces.json")

    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "dispatch.py"),
            "--env-file",
            str(env_file),
            "--harness",
            "opencode",
            "--opencode-protocol",
            "openai",
            "--task-name",
            "oc-smoke",
            "--test-cmd",
            "pytest -q",
            "--dry-run",
            "--task",
            "Create sandbox/oc_smoke.py implementing greet(name: str) -> str and add unit tests.",
        ],
        cwd=str(repo),
        text=True,
        capture_output=True,
        env=env,
    )
    assert proc.returncode == 0, proc.stderr
    assert "Harness  : opencode (protocol=openai" in proc.stdout
    assert "Sandbox  : host" in proc.stdout
    assert "Test cmd : (host) pytest -q" in proc.stdout
    assert "opencode --standalone run --format json --archived --auto" in proc.stdout

    # 2. Telemetry extraction from OpenCode --format json NDJSON
    oc_lines = [
        json.dumps({"type": "step_start", "timestamp": 1000, "sessionID": "ses_1", "part": {"type": "step-start"}}),
        json.dumps({
            "type": "tool_use",
            "timestamp": 1200,
            "sessionID": "ses_1",
            "part": {"type": "tool", "tool": "read", "state": {"status": "completed", "input": {"filePath": "a.py"}}},
        }),
        json.dumps({
            "type": "tool_use",
            "timestamp": 1400,
            "sessionID": "ses_1",
            "part": {"type": "tool", "tool": "bash", "state": {"status": "error", "input": {"command": "false"}, "error": "exit 1"}},
        }),
        json.dumps({
            "type": "text",
            "timestamp": 1800,
            "sessionID": "ses_1",
            "part": {"type": "text", "text": "Implemented feature cleanly.\n\nREPORT COMPLETE"},
        }),
        json.dumps({
            "type": "step_finish",
            "timestamp": 2000,
            "sessionID": "ses_1",
            "part": {
                "type": "step-finish",
                "reason": "stop",
                "tokens": {"input": 100, "output": 40, "cache": {"read": 300, "write": 0}},
            },
        }),
    ]
    tel = dispatch.extract_stream_telemetry(oc_lines)
    assert tel["parse_ok"] is True
    assert tel["harness"] == "opencode"
    assert tel["num_turns"] == 1
    assert tel["tool_calls"] == 2
    assert tel["tool_fails"] == 1
    assert tel["duration_ms"] == 1000
    assert tel["usage"]["input_tokens"] == 100
    assert tel["usage"]["output_tokens"] == 40
    assert tel["usage"]["cache_read_input_tokens"] == 300
    assert tel["cache_hit_pct"] == 75.0
    assert "REPORT COMPLETE" in tel["result"]

    # 3. watch.format_stream_event renders OpenCode events cleanly
    rendered = []
    for ln in oc_lines:
        rendered.extend(watch.format_stream_event(ln, show_all=True, color=False))
    joined = "\n".join(rendered)
    assert "read" in joined and "a.py" in joined
    assert "!ERR" in joined
    assert "REPORT COMPLETE" in joined
    assert "[STEP]" in joined

    # 4. parallel_dispatch forwards --harness
    captured: dict[str, object] = {}

    def _fake_run(cmd, **_kw):
        captured["cmd"] = cmd
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(parallel_dispatch.subprocess, "run", _fake_run)
    parallel_dispatch.run_single_task(
        "python",
        env_file,
        {"task_name": "oc-par", "task": "Implement feature."},
        ".",
        True,
        harness="opencode",
    )
    assert "--harness" in captured["cmd"]
    assert "opencode" in captured["cmd"]


def test_dflash2_spec_mode_moe_cache_and_ultra_ubatch() -> None:
    import colab_config

    sys.path.insert(0, str(ROOT / "colab"))
    import launch_server

    # ultra-a100-80gb defaults to dflash2 (draft_n_max=7) + ubatch=2048 and stays SAFE with vision
    ultra = colab_config.resolve_config(
        cli_overrides={"profile": "ultra-a100-80gb", "vision": True},
        env_dict={},
    )
    assert ultra.spec_mode == "dflash2"
    assert ultra.mtp_draft_max == 7
    assert ultra.ubatch_size == 2048
    assert ultra.dflash_file == "MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf"
    est_ultra = colab_config.estimate_vram_and_speed(ultra)
    assert est_ultra["status"] == "SAFE"

    # Explicit --spec-mode mtp switches back to draft_n_max=3
    ultra_mtp = colab_config.resolve_config(
        cli_overrides={"profile": "ultra-a100-80gb", "spec_mode": "mtp"},
        env_dict={},
    )
    assert ultra_mtp.spec_mode == "mtp"
    assert ultra_mtp.mtp_draft_max == 3

    # MoE expert cache reduces GPU weight footprint on 16GB T4 with 4-bit quant
    t4_4bit_cached = colab_config.resolve_config(
        cli_overrides={
            "profile": "free-t4-16gb",
            "quant": "UD-IQ4_XS",
            "n_cpu_moe": 40,
            "moe_cache_mib": 9216,
            "moe_cache_cpu_share": 0.25,
        },
        env_dict={},
    )
    est_t4 = colab_config.estimate_vram_and_speed(t4_4bit_cached)
    assert est_t4["status"] in ("SAFE", "TIGHT")
    preview = colab_config.build_cli_preview(t4_4bit_cached)
    assert "--n-cpu-moe 40" in preview
    assert "--moe-cache-mib 9216" in preview
    assert "--moe-cache-cpu-share 0.25" in preview

    # launch_server.build_llama_server_cmd emits draft-dflash2 and MoE cache flags accurately
    cfg_raw = colab_config.load_profiles()
    cmd_df = launch_server.build_llama_server_cmd(
        Path("/bin/llama-server"),
        Path("/models/m.gguf"),
        cfg_raw["profiles"]["ultra-a100-80gb"],
        cfg_raw["defaults"],
        "secret",
        spec_mode="dflash2",
        dflash_path=Path("/models/MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf"),
    )
    assert "--spec-type" in cmd_df and "draft-dflash2" in cmd_df
    assert "--spec-draft-model" in cmd_df and "/models/MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf" in cmd_df
    assert "--spec-draft-ngl" in cmd_df and "99" in cmd_df
    assert "--spec-draft-n-max" in cmd_df and "7" in cmd_df

    cmd_moe = launch_server.build_llama_server_cmd(
        Path("/bin/llama-server"),
        Path("/models/m.gguf"),
        cfg_raw["profiles"]["pro-l4-24gb"],
        cfg_raw["defaults"],
        "secret",
        n_cpu_moe=24,
        moe_cache_mib=10240,
        moe_cache_cpu_share=0.2,
    )
    assert "--n-cpu-moe" in cmd_moe and "24" in cmd_moe
    assert "--moe-cache-mib" in cmd_moe and "10240" in cmd_moe
    assert "--moe-cache-cpu-share" in cmd_moe and "0.2" in cmd_moe


def test_local_bridge_openrouter_failover_and_auto_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    import httpx
    from fastapi.testclient import TestClient

    import local_bridge

    or_key = "sk-or-v1-test_secret_fallback_key_1234567890"
    colab_key = "qwen4_colab_secret_key_abcdef123456"
    env_file = tmp_path / ".env"
    env_file.write_text(
        f"COLAB_API_BASE_URL=https://colab-dead.trycloudflare.com\n"
        f"COLAB_API_KEY={colab_key}\n"
        f"COLAB_SERVED_MODEL=qwen4-35b-a3b\n"
        f"OPENROUTER_FALLBACK=1\n"
        f"OPENROUTER_API_KEY={or_key}\n"
        f"OPENROUTER_FALLBACK_MODEL=qwen/qwen4-35b-a3b\n"
        f"OPENROUTER_FALLBACK_REASONING=high\n"
        f"LOCAL_BRIDGE_COLAB_PROBE_TTL=60\n",
        encoding="utf-8",
    )

    calls: list[dict] = []

    def _mock_transport(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8")) if request.content else None
        calls.append({"url": str(request.url), "auth": request.headers.get("authorization", ""), "body": body})
        if "colab-dead.trycloudflare.com" in str(request.url):
            # Simulate Cloudflare quick-tunnel down (HTTP 530)
            return httpx.Response(530, text="Origin unreachable")
        if "openrouter.ai" in str(request.url):
            return httpx.Response(
                200,
                json={"id": "or-1", "model": body["model"], "choices": [{"message": {"content": "from openrouter"}}]},
            )
        if "colab-alive.trycloudflare.com" in str(request.url):
            return httpx.Response(
                200,
                json={"id": "cb-1", "model": body["model"], "choices": [{"message": {"content": "from colab"}}]},
            )
        return httpx.Response(404)

    app = local_bridge.create_bridge_app(
        env_file,
        bridge_url="http://127.0.0.1:4141",
        transport=httpx.MockTransport(_mock_transport),
    )

    with TestClient(app) as tc:
        # 1. Colab returns 530 -> seamlessly fails over to OpenRouter with model rewrite + high reasoning
        r1 = tc.post(
            "/v1/chat/completions",
            json={
                "model": "qwen4-35b-a3b",
                "chat_template_kwargs": {"reasoning_effort": "low"},
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert r1.status_code == 200
        assert r1.headers.get("x-qwen4-route") == "openrouter"
        assert "colab_http_530" in (r1.headers.get("x-qwen4-fallback-reason") or "")
        or_call = calls[-1]
        assert or_call["url"] == "https://openrouter.ai/api/v1/chat/completions"
        assert or_call["auth"] == f"Bearer {or_key}"
        assert or_call["body"]["model"] == "qwen/qwen4-35b-a3b"
        assert or_call["body"]["reasoning"] == {"effort": "high"}
        assert "chat_template_kwargs" not in or_call["body"]

        # 2. /bridge/status shows active_route=openrouter and NEVER leaks either API key
        st = tc.get("/bridge/status")
        assert st.status_code == 200
        assert st.json()["active_route"] == "openrouter"
        assert st.json()["openrouter_key_configured"] is True
        assert or_key not in st.text
        assert colab_key not in st.text

        # 3. /health NEVER fails over to OpenRouter (returns Colab's 530 directly)
        rh = tc.get("/health")
        assert rh.status_code == 530

        # 4. Updating .env with a new live Colab tunnel immediately clears cooldown & returns to Colab
        env_file.write_text(
            f"COLAB_API_BASE_URL=https://colab-alive.trycloudflare.com\n"
            f"COLAB_API_KEY={colab_key}\n"
            f"COLAB_SERVED_MODEL=qwen4-35b-a3b\n"
            f"OPENROUTER_FALLBACK=1\n"
            f"OPENROUTER_API_KEY={or_key}\n",
            encoding="utf-8",
        )
        r2 = tc.post(
            "/v1/chat/completions",
            json={"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "back?"}]},
        )
        assert r2.status_code == 200
        assert r2.headers.get("x-qwen4-route") == "colab"
        assert "colab-alive.trycloudflare.com" in calls[-1]["url"]


def test_opencode_sync_and_dispatch_openrouter_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json
    import types

    import dispatch
    import opencode_setup
    import parallel_dispatch

    monkeypatch.setattr(opencode_setup, "_reload_opencode_best_effort", lambda: False)

    env_file = tmp_path / ".env"
    env_file.write_text(
        "COLAB_PROFILE=ultra-a100-80gb\n"
        "COLAB_SERVED_MODEL=qwen4-35b-a3b\n"
        "OPENROUTER_FALLBACK=1\n"
        "OPENROUTER_FALLBACK_MODEL=qwen/qwen4-35b-a3b\n"
        "OPENROUTER_FALLBACK_REASONING=high\n",
        encoding="utf-8",
    )

    cfg_path = tmp_path / "opencode.json"
    cfg_path.write_text(
        json.dumps(
            opencode_setup.merge_opencode_config(
                {"mcp": {"servers": {"rea": {"type": "local", "command": ["rea", "mcp"]}}}},
                opencode_setup.build_opencode_overlay(
                    bridge_url="http://127.0.0.1:4141",
                    served_model="qwen4-35b-a3b",
                    ctx_size=131072,
                ),
            ),
            indent=2,
        ),
        encoding="utf-8",
    )

    # 1. Colab offline -> opencode sync flips qwen-worker to OpenRouter 1M #high
    res_off = opencode_setup.sync_qwen_worker_route(
        env_file,
        target="auto",
        config_path=cfg_path,
        quiet=True,
        probe_fn=lambda _p: (False, "http_530"),
    )
    assert res_off["ok"] is True
    assert res_off["route"] == "openrouter"
    assert res_off["model"] == "openrouter/qwen/qwen4-35b-a3b#high"
    saved = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert saved["agents"]["qwen-worker"]["model"] == "openrouter/qwen/qwen4-35b-a3b#high"
    assert "rea" in saved["mcp"]["servers"]

    # 2. Colab online -> opencode sync flips qwen-worker back to Colab & updates ctx to 262144
    res_on = opencode_setup.sync_qwen_worker_route(
        env_file,
        target="auto",
        config_path=cfg_path,
        quiet=True,
        probe_fn=lambda _p: (True, "ok"),
    )
    assert res_on["ok"] is True
    assert res_on["route"] == "colab"
    assert res_on["model"] == "qwen4/qwen4-35b-a3b"
    saved2 = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert saved2["agents"]["qwen-worker"]["model"] == "qwen4/qwen4-35b-a3b"
    assert saved2["providers"]["qwen4"]["models"]["qwen4-35b-a3b"]["limit"]["context"] == 262144

    # 3. dispatch.resolve_opencode_route chooses Colab vs OpenRouter and respects --no-fallback
    r_colab = dispatch.resolve_opencode_route(
        env_file, model="qwen4-35b-a3b", probe_fn=lambda _p: (True, "ok")
    )
    assert r_colab["route"] == "colab"
    assert r_colab["opencode_model"] == "qwen4/qwen4-35b-a3b"
    assert r_colab["needs_bridge"] is True

    r_or = dispatch.resolve_opencode_route(
        env_file, model="qwen4-35b-a3b", probe_fn=lambda _p: (False, "http_530")
    )
    assert r_or["route"] == "openrouter"
    assert r_or["opencode_model"] == "openrouter/qwen/qwen4-35b-a3b#high"
    assert r_or["needs_bridge"] is False

    with pytest.raises(RuntimeError, match="fallback is disabled"):
        dispatch.resolve_opencode_route(
            env_file, model="qwen4-35b-a3b", no_fallback=True, probe_fn=lambda _p: (False, "http_530")
        )

    # 4. parallel_dispatch forwards --no-fallback
    captured: dict[str, object] = {}

    def _fake_run(cmd, **_kw):
        captured["cmd"] = cmd
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(parallel_dispatch.subprocess, "run", _fake_run)
    parallel_dispatch.run_single_task(
        "python",
        env_file,
        {"task_name": "fb-par", "task": "Implement feature."},
        ".",
        True,
        harness="opencode",
        no_fallback=True,
    )
    assert "--no-fallback" in captured["cmd"]
