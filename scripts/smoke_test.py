#!/usr/bin/env python3
"""
Phase 4 Automated API & Tool-Calling Smoke Test Suite.

Verifies end-to-end integrity across host, Podman worker container, and Colab Qwen 4:
  1. Tunnel reachability & strict Bearer / x-api-key auth enforcement (401 without / wrong key).
  2. Authenticated `/v1/messages` streaming SSE response from BOTH host and inside Podman.
  3. Claude Code CLI tool-calling accuracy inside the Podman worker container:
     Read a fixture file -> Edit it -> Run a shell command -> Verify exact file mutation & host UID ownership.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent


def load_env(env_path: Path) -> dict[str, str]:
    env: dict[str, str] = {}
    if env_path.exists():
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


def http_status(url: str, headers: dict[str, str], payload: dict | None = None, timeout: int = 30) -> tuple[int, str]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8", errors="replace")


def test_auth_enforcement(base_url: str, api_key: str, model: str) -> None:
    print("\n[TEST 1] Tunnel Reachability & Bearer/x-api-key Auth Enforcement")
    msg_url = f"{base_url}/v1/messages"
    health_url = f"{base_url}/health"
    body = {
        "model": model,
        "max_tokens": 16,
        "messages": [{"role": "user", "content": "Say hi"}],
    }

    code_no_key, _ = http_status(health_url, {})
    assert code_no_key == 401, f"Expected 401 on /health without key, got {code_no_key}"
    print(f"  PASS: GET /health without auth rejected with HTTP {code_no_key}")

    code_bad_key, _ = http_status(
        msg_url,
        {"Content-Type": "application/json", "Authorization": "Bearer wrong-key-00000000"},
        body,
    )
    assert code_bad_key == 401, f"Expected 401 on /v1/messages with wrong key, got {code_bad_key}"
    print(f"  PASS: POST /v1/messages with invalid Bearer rejected with HTTP {code_bad_key}")

    code_ok, health_body = http_status(health_url, {"Authorization": f"Bearer {api_key}"})
    assert code_ok == 200, f"Expected 200 on /health with valid Bearer, got {code_ok}: {health_body}"
    print(f"  PASS: GET /health with valid Bearer returned HTTP 200 -> {health_body.strip()}")


def test_streaming_messages_host(base_url: str, api_key: str, model: str) -> None:
    print("\n[TEST 2A] Host -> Colab POST /v1/messages (SSE Streaming)")
    url = f"{base_url}/v1/messages"
    payload = {
        "model": model,
        "max_tokens": 96,
        "stream": True,
        "messages": [
            {
                "role": "user",
                "content": "Reply with exactly the single token STREAM_OK and nothing else.",
            }
        ],
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
        },
        method="POST",
    )
    t0 = time.monotonic()
    events: list[str] = []
    text_chunks: list[str] = []
    with urllib.request.urlopen(req, timeout=120) as resp:
        assert resp.status == 200, f"Expected HTTP 200, got {resp.status}"
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if line.startswith("event:"):
                events.append(line.split(":", 1)[1].strip())
            elif line.startswith("data:"):
                data_str = line.split(":", 1)[1].strip()
                if data_str and data_str != "[DONE]":
                    try:
                        obj = json.loads(data_str)
                        delta = obj.get("delta") or {}
                        if delta.get("type") == "text_delta" and delta.get("text"):
                            text_chunks.append(delta["text"])
                    except json.JSONDecodeError:
                        pass
    elapsed = time.monotonic() - t0
    assembled = "".join(text_chunks).strip()
    assert "message_start" in events or "content_block_delta" in events, (
        f"Missing expected Anthropic SSE events; observed: {events[:15]}"
    )
    assert len(assembled) > 0, f"Stream yielded empty text! events={events[:20]}"
    print(f"  PASS: Received {len(events)} SSE events in {elapsed:.2f}s | text={assembled!r}")


def test_streaming_from_container(container: str, base_url: str, api_key: str, model: str) -> None:
    print("\n[TEST 2B] Podman Worker Container -> Colab POST /v1/messages (SSE Streaming)")
    payload = json.dumps(
        {
            "model": model,
            "max_tokens": 64,
            "stream": True,
            "messages": [{"role": "user", "content": "Respond with CONTAINER_STREAM_OK."}],
        }
    )
    cmd = [
        "podman",
        "exec",
        container,
        "curl",
        "-sS",
        "-N",
        "--max-time",
        "90",
        "-X",
        "POST",
        f"{base_url}/v1/messages",
        "-H",
        "Content-Type: application/json",
        "-H",
        f"Authorization: Bearer {api_key}",
        "-H",
        "anthropic-version: 2023-06-01",
        "-d",
        payload,
    ]
    t0 = time.monotonic()
    proc = subprocess.run(cmd, text=True, capture_output=True, timeout=110)
    elapsed = time.monotonic() - t0
    assert proc.returncode == 0, f"Container curl failed: {proc.stderr}"
    assert "content_block_delta" in proc.stdout or "message_start" in proc.stdout, (
        f"Container SSE output missing Anthropic events:\n{proc.stdout[:600]}"
    )
    print(f"  PASS: Container streamed Anthropic SSE events successfully in {elapsed:.2f}s")


def test_claude_tool_calling(container: str, base_url: str, api_key: str, model: str, workspace_dir: Path) -> None:
    print("\n[TEST 3] Claude Code CLI Tool-Calling Accuracy (Read + Edit + Bash) inside Podman")
    smoke_dir = workspace_dir / "sandbox" / "_smoke_tool_check"
    smoke_dir.mkdir(parents=True, exist_ok=True)
    fixture = smoke_dir / "target.txt"
    fixture.write_text("STATUS=PENDING\nVALUE=41\n", encoding="utf-8")

    prompt = (
        "In the current directory (/workspace/sandbox/_smoke_tool_check), perform these exact 3 steps using your tools:\n"
        "1. Read `target.txt`.\n"
        "2. Edit `target.txt` so it contains exactly:\n"
        "STATUS=VERIFIED\n"
        "VALUE=42\n"
        "3. Run a bash command `python3 -c \"print(open('target.txt').read().strip())\"` to confirm the file contents.\n"
        "Reply with a brief confirmation once done."
    )

    cmd = [
        "podman",
        "exec",
        "-w",
        "/workspace/sandbox/_smoke_tool_check",
        "-e",
        f"ANTHROPIC_BASE_URL={base_url}",
        "-e",
        f"ANTHROPIC_AUTH_TOKEN={api_key}",
        "-e",
        f"ANTHROPIC_API_KEY={api_key}",
        "-e",
        f"ANTHROPIC_MODEL={model}",
        "-e",
        f"ANTHROPIC_DEFAULT_OPUS_MODEL={model}",
        "-e",
        f"ANTHROPIC_DEFAULT_SONNET_MODEL={model}",
        "-e",
        f"ANTHROPIC_DEFAULT_HAIKU_MODEL={model}",
        "-e",
        f"CLAUDE_CODE_SUBAGENT_MODEL={model}",
        "-e",
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1",
        "-e",
        "CLAUDE_CODE_ATTRIBUTION_HEADER=0",
        container,
        "claude",
        "--bare",
        "-p",
        "--output-format",
        "json",
        "--permission-mode",
        "bypassPermissions",
        "--no-session-persistence",
        "--model",
        model,
        prompt,
    ]

    t0 = time.monotonic()
    try:
        proc = subprocess.run(cmd, text=True, capture_output=True, timeout=240)
        elapsed = time.monotonic() - t0
        if proc.returncode != 0:
            raise AssertionError(
                f"Claude Code exited {proc.returncode}\nSTDOUT:\n{proc.stdout[:1200]}\nSTDERR:\n{proc.stderr[:1200]}"
            )
        new_content = fixture.read_text(encoding="utf-8").strip()
        assert new_content == "STATUS=VERIFIED\nVALUE=42", (
            f"Fixture file was not updated as expected!\nGot:\n{new_content!r}\nClaude stdout:\n{proc.stdout[:1200]}"
        )
        stat_info = fixture.stat()
        assert stat_info.st_uid == os.getuid(), (
            f"Host UID ownership mismatch! file uid={stat_info.st_uid} host uid={os.getuid()}"
        )
        print(
            f"  PASS: Claude Code read, edited, and verified target.txt via Qwen 4 in {elapsed:.2f}s "
            f"(host UID {stat_info.st_uid} preserved!)"
        )
    finally:
        # Clean up temporary fixture directory
        if fixture.exists():
            fixture.unlink()
        try:
            smoke_dir.rmdir()
        except OSError:
            pass


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase 4 API & Claude Code tool-calling smoke tests")
    parser.add_argument("--env-file", type=Path, default=ROOT_DIR / ".env")
    parser.add_argument("--skip-tool-test", action="store_true")
    args = parser.parse_args()

    env = load_env(args.env_file)
    base_url = os.environ.get("COLAB_API_BASE_URL", env.get("COLAB_API_BASE_URL", "")).rstrip("/")
    api_key = os.environ.get("COLAB_API_KEY", env.get("COLAB_API_KEY", ""))
    model = os.environ.get("COLAB_SERVED_MODEL", env.get("COLAB_SERVED_MODEL", "qwen4-35b-a3b"))
    container = os.environ.get("WORKER_CONTAINER_NAME", env.get("WORKER_CONTAINER_NAME", "qwen4-claude-worker"))
    workspace_dir = Path(os.environ.get("WORKSPACE_DIR", env.get("WORKSPACE_DIR", str(ROOT_DIR)))).resolve()

    if not base_url or "replace-with" in base_url or not api_key or "replace-with" in api_key:
        print("ERROR: Configure COLAB_API_BASE_URL and COLAB_API_KEY in .env before running smoke tests.", file=sys.stderr)
        return 2

    print(f"Running smoke tests against {base_url} (model={model}, container={container})")
    test_auth_enforcement(base_url, api_key, model)
    test_streaming_messages_host(base_url, api_key, model)
    test_streaming_from_container(container, base_url, api_key, model)
    if not args.skip_tool_test:
        test_claude_tool_calling(container, base_url, api_key, model, workspace_dir)

    print("\nALL SMOKE TESTS PASSED SUCCESSFULLY.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
