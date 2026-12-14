#!/usr/bin/env python3
"""
Lightweight Authenticated Anthropic-Compatibility Edge Proxy for Colab Qwen 4.

Sits between `cloudflared` (public HTTPS tunnel) and the local inference engine
(`llama-server` or `vLLM` on 127.0.0.1:8081) to guarantee:
  1. Constant-time API key authentication (`Authorization: Bearer <key>` or `x-api-key: <key>`)
     enforced across ALL routes (never exposes unauthenticated inference or metadata).
  2. Automatic model-alias rewriting (any `claude-*` or alias requested by Claude Code CLI
     main/subagent/helper calls is mapped cleanly to the served Qwen 4 model).
  3. Anthropic Messages API payload compatibility normalization (safe handling of Claude Code
     beta fields if upstream rejects them, plus fallback `/v1/messages/count_tokens`).
  4. Zero-buffering SSE passthrough so Claude Code receives token & tool_use deltas immediately.
"""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import math
import os
import signal
import time
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Callable

import httpx
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse

logging.basicConfig(
    level=os.environ.get("PROXY_LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("qwen4-auth-proxy")

UPSTREAM_BASE_URL = os.environ.get("UPSTREAM_BASE_URL", "http://127.0.0.1:18081").rstrip("/")
UPSTREAM_API_KEY = os.environ.get("UPSTREAM_API_KEY", "")
PROXY_API_KEY = os.environ.get("PROXY_API_KEY", "")
SERVED_MODEL_NAME = os.environ.get("SERVED_MODEL_NAME", "qwen4-35b-a3b")
ACTIVE_PROFILE = os.environ.get("ACTIVE_PROFILE", "unknown")
ACTIVE_ENGINE = os.environ.get("ACTIVE_ENGINE", "llama_cpp")
PROXY_REASONING_EFFORT = os.environ.get("PROXY_REASONING_EFFORT", "auto").strip().lower()
PROXY_MTP_ENABLED = os.environ.get("PROXY_MTP_ENABLED", "1") == "1"
PROXY_SPEC_MODE = os.environ.get("PROXY_SPEC_MODE", "mtp" if PROXY_MTP_ENABLED else "off").strip().lower()
PROXY_VISION_ENABLED = os.environ.get("PROXY_VISION_ENABLED", "0") == "1"
PROXY_MMPROJ_OFFLOAD = os.environ.get("PROXY_MMPROJ_OFFLOAD", "0") == "1"
PROXY_SLOT_CTX_SIZE = int(os.environ.get("PROXY_SLOT_CTX_SIZE", "65536"))
PROXY_MAX_OUTPUT_TOKENS = int(os.environ.get("PROXY_MAX_OUTPUT_TOKENS", "16384"))
PROXY_AUTO_PRUNE_OVERFLOW = os.environ.get("PROXY_AUTO_PRUNE_OVERFLOW", "1") == "1"
STRIP_CACHE_CONTROL = os.environ.get("PROXY_STRIP_CACHE_CONTROL", "0") == "1"
NORMALIZE_ADAPTIVE_THINKING = os.environ.get("PROXY_NORMALIZE_ADAPTIVE_THINKING", "1") == "1"
ADAPTIVE_THINKING_BUDGET = int(os.environ.get("PROXY_ADAPTIVE_THINKING_BUDGET", "8192"))
REQUEST_TIMEOUT_SECONDS = float(os.environ.get("PROXY_REQUEST_TIMEOUT", "600"))
# Opt-in idle auto-shutdown watchdog: auto-stop the Colab GPU when the proxy sees no
# authorized non-/health traffic for PROXY_IDLE_TIMEOUT_MINUTES minutes (0 or negative = disabled).
PROXY_IDLE_TIMEOUT_MINUTES = float(os.environ.get("PROXY_IDLE_TIMEOUT_MINUTES", "0"))

_last_activity_ts: float = time.monotonic()


def touch_activity() -> None:
    """Mark the proxy as active (called on every authorized non-/health request)."""
    global _last_activity_ts
    _last_activity_ts = time.monotonic()


def idle_seconds() -> float:
    """Seconds since the last authorized non-/health request (never negative)."""
    return max(0.0, time.monotonic() - _last_activity_ts)


def _default_idle_shutdown() -> None:
    """Cleanly terminate this proxy process group (SIGTERM); bootstrap's supervisor chain tears down."""
    logger.warning(
        "Idle auto-shutdown triggered after %.1f idle seconds; sending SIGTERM to proxy pid=%d",
        idle_seconds(),
        os.getpid(),
    )
    os.kill(os.getpid(), signal.SIGTERM)


def check_idle_shutdown(
    idle_timeout_minutes: float,
    on_shutdown: Callable[[], None] | None = None,
) -> bool:
    """
    Return True and invoke on_shutdown() (default: SIGTERM to this process) when the proxy
    has been idle for at least idle_timeout_minutes. Disabled (False) when idle_timeout_minutes <= 0.
    """
    if idle_timeout_minutes <= 0:
        return False
    if idle_seconds() >= idle_timeout_minutes * 60.0:
        handler = on_shutdown if on_shutdown is not None else _default_idle_shutdown
        handler()
        return True
    return False

HOP_BY_HOP_HEADERS = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "host",
    "content-length",
}

if not PROXY_API_KEY or len(PROXY_API_KEY) < 16:
    raise RuntimeError(
        "PROXY_API_KEY must be set to a strong secret (>= 16 chars). Refusing to start unauthenticated."
    )

_client: httpx.AsyncClient | None = None

ALLOWED_RUNTIME_REASONING_EFFORTS = ("low", "high", "xhigh", "off", "auto")


def get_runtime_config() -> dict[str, Any]:
    """Snapshot of the hot-reloadable runtime configuration knobs."""
    return {
        "idle_timeout_minutes": PROXY_IDLE_TIMEOUT_MINUTES,
        "reasoning_effort": PROXY_REASONING_EFFORT,
        "auto_prune_overflow": PROXY_AUTO_PRUNE_OVERFLOW,
        "max_output_tokens": PROXY_MAX_OUTPUT_TOKENS,
    }


def update_runtime_config(updates: dict[str, Any]) -> tuple[list[str], dict[str, Any]]:
    """
    Validate a dict of runtime config updates and atomically apply them to the module-level
    globals (all-or-nothing: nothing is applied if any key is invalid).

    Supported keys:
      - 'idle_timeout_minutes': float/int >= 0 (also resets the idle countdown via touch_activity()
        so enabling/shortening the timeout never kills the proxy instantly).
      - 'reasoning_effort': one of low/high/xhigh/off/auto (case-insensitive, stripped).
      - 'auto_prune_overflow': bool.
      - 'max_output_tokens': int >= 256 (bool rejected).

    Returns (updated_keys, get_runtime_config()). Raises ValueError on any invalid input.
    """
    global PROXY_IDLE_TIMEOUT_MINUTES, PROXY_REASONING_EFFORT
    global PROXY_AUTO_PRUNE_OVERFLOW, PROXY_MAX_OUTPUT_TOKENS

    if not isinstance(updates, dict):
        raise ValueError("Config updates must be provided as a JSON object.")

    # --- Pass 1: strict validation (no mutation yet -> atomic all-or-nothing apply) ---
    staged: dict[str, Any] = {}
    for key, value in updates.items():
        if key == "idle_timeout_minutes":
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"idle_timeout_minutes must be a number >= 0, got {value!r}")
            if float(value) < 0:
                raise ValueError(f"idle_timeout_minutes must be >= 0, got {value!r}")
            staged[key] = float(value)
        elif key == "reasoning_effort":
            if not isinstance(value, str):
                raise ValueError(f"reasoning_effort must be a string, got {value!r}")
            normalized = value.strip().lower()
            if normalized not in ALLOWED_RUNTIME_REASONING_EFFORTS:
                raise ValueError(
                    f"Invalid reasoning_effort {value!r}. Choose from: {', '.join(ALLOWED_RUNTIME_REASONING_EFFORTS)}"
                )
            staged[key] = normalized
        elif key == "auto_prune_overflow":
            if not isinstance(value, bool):
                raise ValueError(f"auto_prune_overflow must be a boolean, got {value!r}")
            staged[key] = value
        elif key == "max_output_tokens":
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"max_output_tokens must be an integer >= 256, got {value!r}")
            if value < 256:
                raise ValueError(f"max_output_tokens must be >= 256, got {value!r}")
            staged[key] = value
        else:
            raise ValueError(f"Unknown config key {key!r}. Allowed keys: idle_timeout_minutes, reasoning_effort, auto_prune_overflow, max_output_tokens")

    # --- Pass 2: atomic apply ---
    updated_keys: list[str] = []
    for key, value in staged.items():
        if key == "idle_timeout_minutes":
            PROXY_IDLE_TIMEOUT_MINUTES = value
            # Fresh idle countdown so enabling/shortening the timeout live never terminates instantly.
            touch_activity()
        elif key == "reasoning_effort":
            PROXY_REASONING_EFFORT = value
        elif key == "auto_prune_overflow":
            PROXY_AUTO_PRUNE_OVERFLOW = value
        elif key == "max_output_tokens":
            PROXY_MAX_OUTPUT_TOKENS = value
        updated_keys.append(key)
    return updated_keys, get_runtime_config()


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    global _client
    timeout = httpx.Timeout(
        connect=15.0,
        read=REQUEST_TIMEOUT_SECONDS,
        write=60.0,
        pool=30.0,
    )
    limits = httpx.Limits(max_connections=64, max_keepalive_connections=16)
    _client = httpx.AsyncClient(base_url=UPSTREAM_BASE_URL, timeout=timeout, limits=limits)
    logger.info(
        "Auth compat proxy started | upstream=%s model=%s profile=%s engine=%s",
        UPSTREAM_BASE_URL,
        SERVED_MODEL_NAME,
        ACTIVE_PROFILE,
        ACTIVE_ENGINE,
    )
    # The lightweight 30-second idle watchdog ALWAYS runs, even when the timeout starts at 0,
    # so idle_timeout_minutes can be enabled live at runtime via POST /admin/config without
    # restarting the proxy or the LLM backend.
    idle_watchdog_task = asyncio.create_task(_idle_watchdog_loop())
    if PROXY_IDLE_TIMEOUT_MINUTES > 0:
        logger.info("Idle auto-shutdown enabled: %s minutes", PROXY_IDLE_TIMEOUT_MINUTES)
    else:
        logger.info(
            "Idle auto-shutdown disabled at startup (watchdog armed; enable live via POST /admin/config)"
        )
    try:
        yield
    finally:
        idle_watchdog_task.cancel()
        try:
            await idle_watchdog_task
        except (asyncio.CancelledError, Exception):
            pass
        if _client is not None:
            await _client.aclose()


async def _idle_watchdog_loop() -> None:
    """Background loop: check idle auto-shutdown every 30 seconds."""
    while True:
        await asyncio.sleep(30)
        try:
            if check_idle_shutdown(PROXY_IDLE_TIMEOUT_MINUTES):
                logger.warning("Idle auto-shutdown watchdog fired; proxy terminating.")
                return
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("Idle watchdog check failed: %s", exc)


app = FastAPI(title="Qwen4 Authenticated Anthropic Edge Proxy", lifespan=lifespan)


def _extract_presented_key(request: Request) -> str | None:
    x_api_key = request.headers.get("x-api-key")
    if x_api_key:
        return x_api_key.strip()
    auth = request.headers.get("authorization")
    if auth:
        parts = auth.strip().split(None, 1)
        if len(parts) == 2 and parts[0].lower() == "bearer":
            return parts[1].strip()
    return None


def _is_authorized(request: Request) -> bool:
    presented = _extract_presented_key(request)
    if not presented:
        return False
    return hmac.compare_digest(presented.encode("utf-8"), PROXY_API_KEY.encode("utf-8"))


def _unauthorized_response() -> JSONResponse:
    return JSONResponse(
        status_code=401,
        content={
            "type": "error",
            "error": {
                "type": "authentication_error",
                "message": "Invalid or missing API key. Provide Authorization: Bearer <key> or x-api-key.",
            },
        },
        headers={"WWW-Authenticate": "Bearer"},
    )


def _strip_cache_control_recursive(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {
            k: _strip_cache_control_recursive(v)
            for k, v in obj.items()
            if k != "cache_control"
        }
    if isinstance(obj, list):
        return [_strip_cache_control_recursive(item) for item in obj]
    return obj


def _apply_live_reasoning_effort(data: dict[str, Any]) -> dict[str, Any]:
    """Inject the current live reasoning effort as a per-request chat template kwarg.

    llama-server accepts `chat_template_kwargs` per request and it overrides the
    server-level --chat-template-kwargs default. This is what makes TUI Apply Live
    change the actual model behaviour without restarting llama-server.

    `off` is intentionally not injected: the Qwen4 chat template can turn
    `reasoning_effort=off` into an HTTP 500. Existing thinking-block removal below
    still handles the `off` case.
    """
    effort = str(PROXY_REASONING_EFFORT).strip().lower()
    if effort not in ("low", "high", "xhigh"):
        return data
    kwargs = data.get("chat_template_kwargs")
    if not isinstance(kwargs, dict):
        kwargs = {}
    kwargs["reasoning_effort"] = effort
    data["chat_template_kwargs"] = kwargs
    return data


def _normalize_anthropic_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Normalize Claude Code Anthropic payloads for reliable Qwen 4 / llama-server / vLLM execution."""
    data = dict(payload)

    # Always map requested Claude/alias model names to the active served Qwen 4 model
    requested_model = str(data.get("model", ""))
    if requested_model != SERVED_MODEL_NAME:
        data["model"] = SERVED_MODEL_NAME

    # Normalize Anthropic thinking blocks to avoid Qwen4 template conflicts
    thinking = data.get("thinking")
    if PROXY_REASONING_EFFORT == "off":
        # Qwen4 chat template raises an error if enable_thinking=true with reasoning_effort=off
        data.pop("thinking", None)
    elif NORMALIZE_ADAPTIVE_THINKING and isinstance(thinking, dict):
        if thinking.get("type") == "adaptive":
            max_tokens = int(data.get("max_tokens") or 8192)
            budget = min(ADAPTIVE_THINKING_BUDGET, max(1024, max_tokens - 512))
            data["thinking"] = {"type": "enabled", "budget_tokens": budget}

    # Ensure max_tokens is >= 1 and bounded sensibly so Claude Code doesn't blow the slot context
    if "max_tokens" in data and isinstance(data["max_tokens"], int):
        if data["max_tokens"] <= 0:
            data["max_tokens"] = 1
        elif PROXY_MAX_OUTPUT_TOKENS > 0 and data["max_tokens"] > PROXY_MAX_OUTPUT_TOKENS:
            data["max_tokens"] = PROXY_MAX_OUTPUT_TOKENS

    # Drop Anthropic-specific beta-only envelope keys unsupported by local servers
    for unsupported_key in ("context_management", "output_config", "container", "mcp_servers"):
        data.pop(unsupported_key, None)

    if STRIP_CACHE_CONTROL:
        data = _strip_cache_control_recursive(data)

    return _apply_live_reasoning_effort(data)


def _normalize_openai_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Normalize OpenAI Chat Completions payloads for Qwen 4 / llama-server / OpenCode."""
    data = dict(payload)

    # Always map requested alias/model names to the active served Qwen 4 model
    requested_model = str(data.get("model", ""))
    if requested_model != SERVED_MODEL_NAME:
        data["model"] = SERVED_MODEL_NAME

    # Bound max_tokens / max_completion_tokens sensibly
    for tok_key in ("max_tokens", "max_completion_tokens"):
        val = data.get(tok_key)
        if isinstance(val, int) and not isinstance(val, bool):
            if val <= 0:
                data[tok_key] = 1
            elif PROXY_MAX_OUTPUT_TOKENS > 0 and val > PROXY_MAX_OUTPUT_TOKENS:
                data[tok_key] = PROXY_MAX_OUTPUT_TOKENS

    if PROXY_REASONING_EFFORT == "off":
        data.pop("reasoning", None)
        data.pop("reasoning_effort", None)

    return _apply_live_reasoning_effort(data)


def _is_context_overflow_error(status_code: int, body_bytes: bytes) -> bool:
    if status_code != 400:
        return False
    text = body_bytes.decode("utf-8", errors="ignore").lower()
    return (
        "exceeds the available context size" in text
        or "exceed_context_size" in text
        or "maximum context length" in text
    )


def _prune_payload_for_context_overflow(
    payload: dict[str, Any],
    *,
    keep_recent: int = 6,
    max_tool_result_chars: int = 1200,
    aggressive: bool = False,
) -> tuple[dict[str, Any], int]:
    """
    Self-healing fallback when upstream rejects a request with 400 context-overflow.

    Preserves system prompt, the initial user work order (messages[0]), and the most
    recent `keep_recent` messages while trimming bulky older `tool_result` (and in
    aggressive pass, older bulky assistant/user text) blocks so Claude Code can
    continue or complete automatic compaction instead of crashing.
    Returns (pruned_payload, chars_reclaimed).
    """
    import copy

    pruned = copy.deepcopy(payload)
    messages = pruned.get("messages")
    if not isinstance(messages, list) or len(messages) <= 2:
        return pruned, 0

    reclaimed = 0
    end_idx = max(1, len(messages) - keep_recent)
    stub_note = (
        "\n... [trimmed by qwen4-proxy to stay within context window; "
        "re-read targeted line ranges if needed]"
    )
    img_stub_note = "[earlier image omitted by qwen4-proxy to stay within context window]"

    def _is_image_block(blk: dict[str, Any]) -> bool:
        return blk.get("type") in ("image", "image_url", "input_image")

    def _estimate_block_chars(blk: dict[str, Any]) -> int:
        try:
            return len(json.dumps(blk, ensure_ascii=False))
        except Exception:
            return 4096

    for idx in range(1, end_idx):
        msg = messages[idx]
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or "").lower()
        content = msg.get("content")
        if isinstance(content, str):
            limit = max_tool_result_chars if (aggressive or role == "tool") else max_tool_result_chars * 2
            if len(content) > limit:
                reclaimed += len(content) - limit
                msg["content"] = content[:limit] + stub_note
        elif isinstance(content, list):
            new_blocks: list[Any] = []
            for block in content:
                if not isinstance(block, dict):
                    new_blocks.append(block)
                    continue
                btype = block.get("type")
                if _is_image_block(block):
                    orig_size = _estimate_block_chars(block)
                    reclaimed += max(1, orig_size - len(img_stub_note))
                    new_blocks.append({"type": "text", "text": img_stub_note})
                    continue
                if btype == "tool_result":
                    sub = block.get("content")
                    if isinstance(sub, str) and len(sub) > max_tool_result_chars:
                        reclaimed += len(sub) - max_tool_result_chars
                        block["content"] = sub[:max_tool_result_chars] + stub_note
                    elif isinstance(sub, list):
                        new_sub: list[Any] = []
                        for item in sub:
                            if isinstance(item, dict) and _is_image_block(item):
                                orig_size = _estimate_block_chars(item)
                                reclaimed += max(1, orig_size - len(img_stub_note))
                                new_sub.append({"type": "text", "text": img_stub_note})
                                continue
                            if isinstance(item, dict) and isinstance(item.get("text"), str):
                                txt = item["text"]
                                if len(txt) > max_tool_result_chars:
                                    reclaimed += len(txt) - max_tool_result_chars
                                    item["text"] = txt[:max_tool_result_chars] + stub_note
                            new_sub.append(item)
                        block["content"] = new_sub
                elif (aggressive or role == "tool") and btype in ("text", "thinking"):
                    key = "text" if btype == "text" else "thinking"
                    txt = block.get(key)
                    if isinstance(txt, str) and len(txt) > max_tool_result_chars:
                        reclaimed += len(txt) - max_tool_result_chars
                        block[key] = txt[:max_tool_result_chars] + stub_note
                new_blocks.append(block)
            msg["content"] = new_blocks

    # Also ensure max_tokens / max_completion_tokens leaves room when retrying after overflow
    for tok_key in ("max_tokens", "max_completion_tokens"):
        if isinstance(pruned.get(tok_key), int) and pruned[tok_key] > 4096:
            pruned[tok_key] = 4096

    return pruned, reclaimed


def _build_upstream_headers(request: Request, is_json: bool = False) -> dict[str, str]:
    headers: dict[str, str] = {}
    for k, v in request.headers.items():
        lk = k.lower()
        if lk in HOP_BY_HOP_HEADERS or lk in ("authorization", "x-api-key"):
            continue
        headers[k] = v

    if is_json:
        headers["content-type"] = "application/json"

    upstream_token = UPSTREAM_API_KEY or PROXY_API_KEY
    headers["authorization"] = f"Bearer {upstream_token}"
    headers["x-api-key"] = upstream_token
    return headers


def _filter_response_headers(upstream_headers: httpx.Headers) -> dict[str, str]:
    filtered: dict[str, str] = {}
    for k, v in upstream_headers.items():
        if k.lower() in HOP_BY_HOP_HEADERS:
            continue
        filtered[k] = v
    return filtered


def _estimate_tokens_fallback(payload: dict[str, Any]) -> int:
    serialized = json.dumps(payload, ensure_ascii=False)
    return max(1, math.ceil(len(serialized) / 3.8))


@app.get("/health")
async def health(request: Request) -> Response:
    if not _is_authorized(request):
        return _unauthorized_response()

    assert _client is not None
    upstream_status = "unknown"
    upstream_code = 0
    try:
        upstream_headers = _build_upstream_headers(request)
        resp = await _client.get("/health", headers=upstream_headers, timeout=10.0)
        upstream_code = resp.status_code
        if resp.status_code == 200:
            upstream_status = "ok"
        else:
            upstream_status = f"http_{resp.status_code}"
    except Exception as exc:
        upstream_status = f"unreachable: {type(exc).__name__}"

    ok = upstream_status == "ok"
    return JSONResponse(
        status_code=200 if ok else 503,
        content={
            "status": "ok" if ok else "degraded",
            "upstream_status": upstream_status,
            "upstream_http_code": upstream_code,
            "model": SERVED_MODEL_NAME,
            "profile": ACTIVE_PROFILE,
            "engine": ACTIVE_ENGINE,
            "reasoning_effort": PROXY_REASONING_EFFORT,
            "mtp_enabled": PROXY_MTP_ENABLED,
            "spec_mode": PROXY_SPEC_MODE,
            "vision_enabled": PROXY_VISION_ENABLED,
            "mmproj_offload": PROXY_MMPROJ_OFFLOAD,
            "slot_ctx_size": PROXY_SLOT_CTX_SIZE,
            "auto_prune_overflow": PROXY_AUTO_PRUNE_OVERFLOW,
            "idle_seconds": round(idle_seconds(), 1),
            "idle_timeout_minutes": PROXY_IDLE_TIMEOUT_MINUTES,
        },
    )


@app.get("/v1/models")
async def list_models(request: Request) -> Response:
    if not _is_authorized(request):
        return _unauthorized_response()

    assert _client is not None
    upstream_headers = _build_upstream_headers(request)
    try:
        resp = await _client.get("/v1/models", headers=upstream_headers, timeout=15.0)
        if resp.status_code == 200:
            return Response(
                content=resp.content,
                status_code=resp.status_code,
                media_type=resp.headers.get("content-type", "application/json"),
            )
    except Exception as exc:
        logger.warning("Upstream /v1/models fallback triggered: %s", exc)

    return JSONResponse(
        content={
            "object": "list",
            "data": [
                {
                    "id": SERVED_MODEL_NAME,
                    "object": "model",
                    "owned_by": "qwen4-colab",
                }
            ],
        }
    )


@app.post("/v1/messages/count_tokens")
async def count_tokens(request: Request) -> Response:
    if not _is_authorized(request):
        return _unauthorized_response()

    touch_activity()
    assert _client is not None
    raw_body = await request.body()
    try:
        payload = json.loads(raw_body)
    except json.JSONDecodeError:
        return JSONResponse(
            status_code=400,
            content={"type": "error", "error": {"type": "invalid_request_error", "message": "Invalid JSON body"}},
        )

    normalized = _normalize_anthropic_payload(payload)
    upstream_headers = _build_upstream_headers(request, is_json=True)
    try:
        resp = await _client.post(
            "/v1/messages/count_tokens",
            headers=upstream_headers,
            content=json.dumps(normalized).encode("utf-8"),
            timeout=30.0,
        )
        if resp.status_code == 200:
            return Response(
                content=resp.content,
                status_code=200,
                media_type=resp.headers.get("content-type", "application/json"),
            )
    except Exception as exc:
        logger.warning("count_tokens upstream failed (%s); returning fallback estimate", exc)

    return JSONResponse(content={"input_tokens": _estimate_tokens_fallback(normalized)})


@app.post("/v1/messages")
async def anthropic_messages(request: Request) -> Response:
    if not _is_authorized(request):
        return _unauthorized_response()

    touch_activity()
    assert _client is not None
    t0 = time.monotonic()
    raw_body = await request.body()
    try:
        payload = json.loads(raw_body)
    except json.JSONDecodeError:
        return JSONResponse(
            status_code=400,
            content={"type": "error", "error": {"type": "invalid_request_error", "message": "Invalid JSON body"}},
        )

    orig_model = payload.get("model", "")
    is_stream = bool(payload.get("stream", False))
    tools_count = len(payload.get("tools", [])) if isinstance(payload.get("tools"), list) else 0
    normalized = _normalize_anthropic_payload(payload)
    encoded_body = json.dumps(normalized, ensure_ascii=False).encode("utf-8")
    upstream_headers = _build_upstream_headers(request, is_json=True)

    if is_stream:
        candidate = normalized
        attempt_plans = [
            (False, 0, 0),
            (False, 6, 1200),
            (True, 3, 400),
        ]
        max_attempts = len(attempt_plans) if PROXY_AUTO_PRUNE_OVERFLOW else 1
        last_err_body = b""
        last_status = 500
        last_ct = "application/json"

        for idx in range(max_attempts):
            if idx > 0:
                aggressive, keep_recent, max_chars = attempt_plans[idx]
                candidate, reclaimed = _prune_payload_for_context_overflow(
                    candidate,
                    keep_recent=keep_recent,
                    max_tool_result_chars=max_chars,
                    aggressive=aggressive,
                )
                if reclaimed <= 0:
                    break
                logger.warning(
                    "Context overflow self-heal pass %d (aggressive=%s): reclaimed %d chars; retrying /v1/messages",
                    idx,
                    aggressive,
                    reclaimed,
                )

            encoded_try = json.dumps(candidate, ensure_ascii=False).encode("utf-8")
            req = _client.build_request(
                "POST",
                "/v1/messages",
                headers=upstream_headers,
                content=encoded_try,
            )
            upstream_resp = await _client.send(req, stream=True)
            resp_headers = _filter_response_headers(upstream_resp.headers)
            resp_headers["Cache-Control"] = "no-cache"
            resp_headers["X-Accel-Buffering"] = "no"

            if upstream_resp.status_code < 400:
                async def _stream_generator(resp: httpx.Response = upstream_resp) -> AsyncIterator[bytes]:
                    try:
                        async for chunk in resp.aiter_raw():
                            if chunk:
                                touch_activity()
                                yield chunk
                    finally:
                        await resp.aclose()
                        elapsed_ms = int((time.monotonic() - t0) * 1000)
                        logger.info(
                            "POST /v1/messages stream=true orig_model=%s->%s tools=%d status=%d latency_ms=%d",
                            orig_model,
                            SERVED_MODEL_NAME,
                            tools_count,
                            resp.status_code,
                            elapsed_ms,
                        )

                return StreamingResponse(
                    _stream_generator(),
                    status_code=upstream_resp.status_code,
                    headers=resp_headers,
                    media_type=upstream_resp.headers.get("content-type", "text/event-stream"),
                )

            last_err_body = await upstream_resp.aread()
            last_status = upstream_resp.status_code
            last_ct = upstream_resp.headers.get("content-type", "application/json")
            await upstream_resp.aclose()
            if not (PROXY_AUTO_PRUNE_OVERFLOW and _is_context_overflow_error(last_status, last_err_body)):
                break

        elapsed_ms = int((time.monotonic() - t0) * 1000)
        logger.warning(
            "POST /v1/messages stream=true orig_model=%s tools=%d status=%d latency_ms=%d detail=%s",
            orig_model,
            tools_count,
            last_status,
            elapsed_ms,
            last_err_body.decode("utf-8", errors="ignore")[:300],
        )
        return Response(content=last_err_body, status_code=last_status, media_type=last_ct)

    # Non-streaming request (with identical overflow self-heal)
    candidate = normalized
    attempt_plans = [(False, 0, 0), (False, 6, 1200), (True, 3, 400)]
    max_attempts = len(attempt_plans) if PROXY_AUTO_PRUNE_OVERFLOW else 1
    upstream_resp = None
    for idx in range(max_attempts):
        if idx > 0:
            aggressive, keep_recent, max_chars = attempt_plans[idx]
            candidate, reclaimed = _prune_payload_for_context_overflow(
                candidate, keep_recent=keep_recent, max_tool_result_chars=max_chars, aggressive=aggressive
            )
            if reclaimed <= 0:
                break
            logger.warning(
                "Context overflow self-heal pass %d (non-stream): reclaimed %d chars; retrying",
                idx,
                reclaimed,
            )
        encoded_try = json.dumps(candidate, ensure_ascii=False).encode("utf-8")
        upstream_resp = await _client.post(
            "/v1/messages",
            headers=upstream_headers,
            content=encoded_try,
        )
        if upstream_resp.status_code < 400 or not (
            PROXY_AUTO_PRUNE_OVERFLOW and _is_context_overflow_error(upstream_resp.status_code, upstream_resp.content)
        ):
            break

    assert upstream_resp is not None
    elapsed_ms = int((time.monotonic() - t0) * 1000)
    logger.info(
        "POST /v1/messages stream=false orig_model=%s->%s tools=%d status=%d latency_ms=%d",
        orig_model,
        SERVED_MODEL_NAME,
        tools_count,
        upstream_resp.status_code,
        elapsed_ms,
    )
    return Response(
        content=upstream_resp.content,
        status_code=upstream_resp.status_code,
        headers=_filter_response_headers(upstream_resp.headers),
        media_type=upstream_resp.headers.get("content-type", "application/json"),
    )


@app.post("/v1/chat/completions")
async def openai_chat_completions(request: Request) -> Response:
    """First-class OpenAI Chat Completions route with model mapping, live reasoning, and image/context overflow self-heal."""
    if not _is_authorized(request):
        return _unauthorized_response()

    touch_activity()
    assert _client is not None
    t0 = time.monotonic()
    raw_body = await request.body()
    try:
        payload = json.loads(raw_body)
    except json.JSONDecodeError:
        return JSONResponse(
            status_code=400,
            content={"error": {"type": "invalid_request_error", "message": "Invalid JSON body"}},
        )
    if not isinstance(payload, dict):
        return JSONResponse(
            status_code=400,
            content={"error": {"type": "invalid_request_error", "message": "Request body must be a JSON object"}},
        )

    orig_model = payload.get("model", "")
    is_stream = bool(payload.get("stream", False))
    tools_count = len(payload.get("tools", [])) if isinstance(payload.get("tools"), list) else 0
    normalized = _normalize_openai_payload(payload)
    upstream_headers = _build_upstream_headers(request, is_json=True)
    attempt_plans = [(False, 0, 0), (False, 6, 1200), (True, 3, 400)]
    max_attempts = len(attempt_plans) if PROXY_AUTO_PRUNE_OVERFLOW else 1

    if is_stream:
        candidate = normalized
        last_err_body = b""
        last_status = 500
        last_ct = "application/json"

        for idx in range(max_attempts):
            if idx > 0:
                aggressive, keep_recent, max_chars = attempt_plans[idx]
                candidate, reclaimed = _prune_payload_for_context_overflow(
                    candidate,
                    keep_recent=keep_recent,
                    max_tool_result_chars=max_chars,
                    aggressive=aggressive,
                )
                if reclaimed <= 0:
                    break
                logger.warning(
                    "Context overflow self-heal pass %d (aggressive=%s): reclaimed %d chars; retrying /v1/chat/completions",
                    idx,
                    aggressive,
                    reclaimed,
                )

            encoded_try = json.dumps(candidate, ensure_ascii=False).encode("utf-8")
            req = _client.build_request(
                "POST",
                "/v1/chat/completions",
                headers=upstream_headers,
                content=encoded_try,
            )
            upstream_resp = await _client.send(req, stream=True)
            resp_headers = _filter_response_headers(upstream_resp.headers)
            resp_headers["Cache-Control"] = "no-cache"
            resp_headers["X-Accel-Buffering"] = "no"

            if upstream_resp.status_code < 400:
                async def _openai_stream_generator(resp: httpx.Response = upstream_resp) -> AsyncIterator[bytes]:
                    try:
                        async for chunk in resp.aiter_raw():
                            if chunk:
                                touch_activity()
                                yield chunk
                    finally:
                        await resp.aclose()
                        elapsed_ms = int((time.monotonic() - t0) * 1000)
                        logger.info(
                            "POST /v1/chat/completions stream=true orig_model=%s->%s tools=%d status=%d latency_ms=%d",
                            orig_model,
                            SERVED_MODEL_NAME,
                            tools_count,
                            resp.status_code,
                            elapsed_ms,
                        )

                return StreamingResponse(
                    _openai_stream_generator(),
                    status_code=upstream_resp.status_code,
                    headers=resp_headers,
                    media_type=upstream_resp.headers.get("content-type", "text/event-stream"),
                )

            last_err_body = await upstream_resp.aread()
            last_status = upstream_resp.status_code
            last_ct = upstream_resp.headers.get("content-type", "application/json")
            await upstream_resp.aclose()
            if not (PROXY_AUTO_PRUNE_OVERFLOW and _is_context_overflow_error(last_status, last_err_body)):
                break

        elapsed_ms = int((time.monotonic() - t0) * 1000)
        logger.warning(
            "POST /v1/chat/completions stream=true orig_model=%s tools=%d status=%d latency_ms=%d detail=%s",
            orig_model,
            tools_count,
            last_status,
            elapsed_ms,
            last_err_body.decode("utf-8", errors="ignore")[:300],
        )
        return Response(content=last_err_body, status_code=last_status, media_type=last_ct)

    # Non-streaming OpenAI chat completions (with identical overflow self-heal)
    candidate = normalized
    upstream_resp = None
    for idx in range(max_attempts):
        if idx > 0:
            aggressive, keep_recent, max_chars = attempt_plans[idx]
            candidate, reclaimed = _prune_payload_for_context_overflow(
                candidate,
                keep_recent=keep_recent,
                max_tool_result_chars=max_chars,
                aggressive=aggressive,
            )
            if reclaimed <= 0:
                break
            logger.warning(
                "Context overflow self-heal pass %d (non-stream /v1/chat/completions): reclaimed %d chars; retrying",
                idx,
                reclaimed,
            )
        encoded_try = json.dumps(candidate, ensure_ascii=False).encode("utf-8")
        upstream_resp = await _client.post(
            "/v1/chat/completions",
            headers=upstream_headers,
            content=encoded_try,
        )
        if upstream_resp.status_code < 400 or not (
            PROXY_AUTO_PRUNE_OVERFLOW and _is_context_overflow_error(upstream_resp.status_code, upstream_resp.content)
        ):
            break

    assert upstream_resp is not None
    elapsed_ms = int((time.monotonic() - t0) * 1000)
    logger.info(
        "POST /v1/chat/completions stream=false orig_model=%s->%s tools=%d status=%d latency_ms=%d",
        orig_model,
        SERVED_MODEL_NAME,
        tools_count,
        upstream_resp.status_code,
        elapsed_ms,
    )
    return Response(
        content=upstream_resp.content,
        status_code=upstream_resp.status_code,
        headers=_filter_response_headers(upstream_resp.headers),
        media_type=upstream_resp.headers.get("content-type", "application/json"),
    )


@app.get("/admin/config")
async def admin_get_config(request: Request) -> Response:
    """Read-only view of the hot-reloadable runtime config (does NOT count as activity)."""
    if not _is_authorized(request):
        return _unauthorized_response()

    return JSONResponse(
        content={
            "status": "ok",
            "config": get_runtime_config(),
            "idle_seconds": round(idle_seconds(), 1),
        }
    )


@app.post("/admin/config")
async def admin_update_config(request: Request) -> Response:
    """Zero-downtime runtime config hot-reload (idle timeout, reasoning effort, pruning, max tokens)."""
    if not _is_authorized(request):
        return _unauthorized_response()

    raw_body = await request.body()
    try:
        body = json.loads(raw_body)
    except json.JSONDecodeError:
        return JSONResponse(
            status_code=400,
            content={"type": "error", "error": {"type": "invalid_request_error", "message": "Invalid JSON body"}},
        )
    if not isinstance(body, dict):
        return JSONResponse(
            status_code=400,
            content={"type": "error", "error": {"type": "invalid_request_error", "message": "Config body must be a JSON object"}},
        )

    try:
        updated_keys, cfg = update_runtime_config(body)
    except ValueError as exc:
        return JSONResponse(
            status_code=422,
            content={"type": "error", "error": {"type": "invalid_request_error", "message": str(exc)}},
        )

    logger.info(
        "Runtime config hot-reloaded via POST /admin/config: %s",
        ", ".join(f"{k}={cfg[k]!r}" for k in updated_keys) or "(no keys)",
    )
    return JSONResponse(
        content={
            "status": "ok",
            "updated": updated_keys,
            "config": cfg,
            "idle_seconds": round(idle_seconds(), 1),
        }
    )


@app.api_route("/{full_path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH"])
async def catch_all_proxy(full_path: str, request: Request) -> Response:
    """Authenticate and forward other OpenAI/Anthropic compatible routes (e.g., /v1/chat/completions)."""
    if not _is_authorized(request):
        return _unauthorized_response()

    touch_activity()
    assert _client is not None
    raw_body = await request.body()
    is_json = "application/json" in request.headers.get("content-type", "").lower()
    if is_json and raw_body:
        try:
            body_obj = json.loads(raw_body)
            if isinstance(body_obj, dict):
                if "model" in body_obj:
                    body_obj["model"] = SERVED_MODEL_NAME
                body_obj = _apply_live_reasoning_effort(body_obj)
                raw_body = json.dumps(body_obj, ensure_ascii=False).encode("utf-8")
        except json.JSONDecodeError:
            pass

    upstream_headers = _build_upstream_headers(request, is_json=is_json)
    url_path = f"/{full_path}"
    if request.url.query:
        url_path = f"{url_path}?{request.url.query}"

    req = _client.build_request(
        request.method,
        url_path,
        headers=upstream_headers,
        content=raw_body,
    )
    upstream_resp = await _client.send(req, stream=True)
    content_type = upstream_resp.headers.get("content-type", "application/octet-stream")
    if "text/event-stream" in content_type.lower():
        resp_headers = _filter_response_headers(upstream_resp.headers)
        resp_headers["Cache-Control"] = "no-cache"
        resp_headers["X-Accel-Buffering"] = "no"

        async def _pass_stream() -> AsyncIterator[bytes]:
            try:
                async for chunk in upstream_resp.aiter_raw():
                    if chunk:
                        touch_activity()
                        yield chunk
            finally:
                await upstream_resp.aclose()

        return StreamingResponse(
            _pass_stream(),
            status_code=upstream_resp.status_code,
            headers=resp_headers,
            media_type=content_type,
        )

    body_bytes = await upstream_resp.aread()
    await upstream_resp.aclose()
    return Response(
        content=body_bytes,
        status_code=upstream_resp.status_code,
        headers=_filter_response_headers(upstream_resp.headers),
        media_type=content_type,
    )


if __name__ == "__main__":
    import uvicorn

    host = os.environ.get("PROXY_HOST", "127.0.0.1")
    port = int(os.environ.get("PROXY_PORT", "18080"))
    uvicorn.run(app, host=host, port=port, log_level=os.environ.get("PROXY_LOG_LEVEL", "info").lower())
