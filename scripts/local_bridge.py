#!/usr/bin/env python3
"""
Fixed Local Loopback Bridge for Colab Qwen 4 (`qwen4-worker bridge`) with Automatic OpenRouter Failover.

Exposes a permanent loopback URL (default: http://127.0.0.1:4141) so local harnesses
(OpenCode, Antigravity, Claude Code, curl, scripts) never need to update their baseURL
or API key when Cloudflare Quick Tunnel URLs rotate across `qwen4-worker up` / `reconnect`.

How it works:
  - Strictly binds to loopback (`127.0.0.1` / `localhost` / `::1`) so it is never exposed on LAN.
  - Watches `.env` mtime/size on every request and hot-reloads `COLAB_API_BASE_URL`,
    `COLAB_API_KEY`, and OpenRouter fallback settings automatically with zero restart.
  - Primary route: forwards to Colab Qwen 4 injecting `COLAB_API_KEY` (`X-Qwen4-Route: colab`).
  - Automatic Failover (Layer 2): when Colab is offline / unreachable / returns gateway-down
    (502/503/504/520-530) and `OPENROUTER_FALLBACK=1` with `OPENROUTER_API_KEY` set, seamlessly
    routes `/v1/*` requests to OpenRouter (`qwen/qwen4-35b-a3b`, `reasoning: {effort: "high"}`,
    1M context) with `X-Qwen4-Route: openrouter`.
  - Automatic Recovery: after a short negative-cache cooldown (default 15s, or immediately when
    `.env` is updated by `qwen4-worker up`), requests automatically switch back to Colab!
  - Exposes `GET /bridge/status` (redacted; never exposes `COLAB_API_KEY` or `OPENROUTER_API_KEY`).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, AsyncIterator

import httpx
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
DEFAULT_ENV_FILE = ROOT_DIR / ".env"
LOGS_DIR = ROOT_DIR / "logs"
BRIDGE_PID_FILE = LOGS_DIR / "bridge.pid"
BRIDGE_LOG_FILE = LOGS_DIR / "bridge.log"

DEFAULT_BRIDGE_HOST = "127.0.0.1"
DEFAULT_BRIDGE_PORT = 4141
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}

DEFAULT_OPENROUTER_BASE_URL = "https://openrouter.ai/api"
DEFAULT_OPENROUTER_MODEL = "qwen/qwen4-35b-a3b"
DEFAULT_OPENROUTER_REASONING = "high"
DEFAULT_COLAB_PROBE_TTL_SECONDS = 15.0

COLAB_GATEWAY_DOWN_CODES = {502, 503, 504, 520, 521, 522, 523, 524, 525, 526, 530}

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

logger = logging.getLogger("qwen4-local-bridge")

sys.path.insert(0, str(SCRIPT_DIR))
import colab_config  # noqa: E402


def _parse_bool_flag(raw: Any, default: bool = True) -> bool:
    if raw is None or str(raw).strip() == "":
        return default
    s = str(raw).strip().lower()
    if s in ("1", "true", "yes", "on"):
        return True
    if s in ("0", "false", "no", "off"):
        return False
    return default


def resolve_openrouter_fallback_spec(env: dict[str, str]) -> dict[str, Any]:
    """Resolve OpenRouter fallback configuration from merged .env / process env."""
    enabled = _parse_bool_flag(
        os.environ.get("OPENROUTER_FALLBACK", env.get("OPENROUTER_FALLBACK", "1")),
        default=True,
    )
    base_url = (
        os.environ.get("OPENROUTER_BASE_URL")
        or env.get("OPENROUTER_BASE_URL")
        or DEFAULT_OPENROUTER_BASE_URL
    ).strip().rstrip("/")
    model = (
        os.environ.get("OPENROUTER_FALLBACK_MODEL")
        or env.get("OPENROUTER_FALLBACK_MODEL")
        or DEFAULT_OPENROUTER_MODEL
    ).strip() or DEFAULT_OPENROUTER_MODEL
    reasoning = (
        os.environ.get("OPENROUTER_FALLBACK_REASONING")
        or env.get("OPENROUTER_FALLBACK_REASONING")
        or DEFAULT_OPENROUTER_REASONING
    ).strip().lower()
    api_key = (
        os.environ.get("OPENROUTER_API_KEY")
        or env.get("OPENROUTER_API_KEY")
        or ""
    ).strip()
    if "replace-with" in api_key:
        api_key = ""

    clean_model = model.removeprefix("openrouter/")
    opencode_model = (
        f"openrouter/{clean_model}#{reasoning}"
        if reasoning not in ("", "off", "none")
        else f"openrouter/{clean_model}"
    )
    return {
        "enabled": enabled,
        "base_url": base_url,
        "model": clean_model,
        "reasoning": reasoning,
        "api_key": api_key,
        "key_configured": len(api_key) >= 12,
        "opencode_model": opencode_model,
    }


def check_colab_alive(
    env_path: Path = DEFAULT_ENV_FILE,
    *,
    timeout: float = 3.0,
) -> tuple[bool, str]:
    """Quick live probe of the Colab /health endpoint from `.env`. Never raises."""
    env = colab_config.load_env_file(env_path)
    base_url = (env.get("COLAB_API_BASE_URL") or "").strip().rstrip("/")
    api_key = (env.get("COLAB_API_KEY") or "").strip()
    if not base_url or "replace-with" in base_url or not api_key or "replace-with" in api_key:
        return False, "unconfigured"
    req = urllib.request.Request(
        f"{base_url}/health",
        headers={
            "Authorization": f"Bearer {api_key}",
            "x-api-key": api_key,
            "User-Agent": "qwen4-health-probe/1.0",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status == 200:
                return True, "ok"
            return False, f"http_{resp.status}"
    except urllib.error.HTTPError as exc:
        return False, f"http_{exc.code}"
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return False, f"{type(exc).__name__}: {exc}"


@dataclass
class UpstreamTarget:
    base_url: str
    api_key: str
    served_model: str
    profile: str
    configured: bool
    fallback_enabled: bool = True
    openrouter_base_url: str = DEFAULT_OPENROUTER_BASE_URL
    openrouter_api_key: str = ""
    openrouter_model: str = DEFAULT_OPENROUTER_MODEL
    openrouter_reasoning: str = DEFAULT_OPENROUTER_REASONING
    probe_ttl_seconds: float = DEFAULT_COLAB_PROBE_TTL_SECONDS
    env_generation: int = 0

    @property
    def openrouter_ready(self) -> bool:
        return self.fallback_enabled and len(self.openrouter_api_key) >= 12


class DynamicEnvTargetResolver:
    """Reloads Colab upstream + OpenRouter fallback config from `.env` whenever the file changes."""

    def __init__(self, env_path: Path) -> None:
        self.env_path = env_path
        self._cached_stat: tuple[int, int] | None = None
        self._cached_target: UpstreamTarget | None = None
        self._generation: int = 0

    def get_target(self) -> UpstreamTarget:
        stat_key: tuple[int, int] | None = None
        try:
            st = self.env_path.stat()
            stat_key = (st.st_mtime_ns, st.st_size)
        except OSError:
            stat_key = None

        if self._cached_target is not None and stat_key == self._cached_stat:
            return self._cached_target

        self._generation += 1
        env = colab_config.load_env_file(self.env_path) if stat_key is not None else {}
        base_url = (env.get("COLAB_API_BASE_URL") or "").strip().rstrip("/")
        api_key = (env.get("COLAB_API_KEY") or "").strip()
        served_model = (env.get("COLAB_SERVED_MODEL") or "qwen4-35b-a3b").strip()
        profile = (env.get("COLAB_PROFILE") or "unknown").strip()
        configured = bool(
            base_url
            and "replace-with" not in base_url
            and api_key
            and "replace-with" not in api_key
            and len(api_key) >= 16
        )
        fb = resolve_openrouter_fallback_spec(env)
        raw_ttl = os.environ.get("LOCAL_BRIDGE_COLAB_PROBE_TTL", env.get("LOCAL_BRIDGE_COLAB_PROBE_TTL", ""))
        try:
            probe_ttl = max(0.0, float(raw_ttl)) if str(raw_ttl).strip() else DEFAULT_COLAB_PROBE_TTL_SECONDS
        except ValueError:
            probe_ttl = DEFAULT_COLAB_PROBE_TTL_SECONDS

        target = UpstreamTarget(
            base_url=base_url,
            api_key=api_key,
            served_model=served_model,
            profile=profile,
            configured=configured,
            fallback_enabled=bool(fb["enabled"]),
            openrouter_base_url=str(fb["base_url"]),
            openrouter_api_key=str(fb["api_key"]),
            openrouter_model=str(fb["model"]),
            openrouter_reasoning=str(fb["reasoning"]),
            probe_ttl_seconds=probe_ttl,
            env_generation=self._generation,
        )
        self._cached_stat = stat_key
        self._cached_target = target
        return target


def resolve_bridge_endpoint(env_path: Path = DEFAULT_ENV_FILE) -> tuple[str, int]:
    """Resolve bridge bind host and port from process env / `.env`."""
    env = colab_config.load_env_file(env_path)
    host = (
        os.environ.get("LOCAL_BRIDGE_HOST")
        or env.get("LOCAL_BRIDGE_HOST")
        or DEFAULT_BRIDGE_HOST
    ).strip() or DEFAULT_BRIDGE_HOST
    raw_port = (
        os.environ.get("LOCAL_BRIDGE_PORT")
        or env.get("LOCAL_BRIDGE_PORT")
        or str(DEFAULT_BRIDGE_PORT)
    ).strip()
    try:
        port = int(raw_port)
    except ValueError:
        port = DEFAULT_BRIDGE_PORT
    if not (1 <= port <= 65535):
        raise ValueError(f"Invalid LOCAL_BRIDGE_PORT: {port}")
    if host.lower() not in LOOPBACK_HOSTS:
        raise ValueError(
            f"Refusing to bind local bridge to non-loopback host {host!r}. "
            "Use 127.0.0.1, localhost, or ::1."
        )
    return host, port


def bridge_base_url(env_path: Path = DEFAULT_ENV_FILE) -> str:
    host, port = resolve_bridge_endpoint(env_path)
    if ":" in host and not host.startswith("["):
        return f"http://[{host}]:{port}"
    return f"http://{host}:{port}"


def _filter_request_headers(
    request: Request,
    api_key: str,
    *,
    is_openrouter: bool = False,
) -> dict[str, str]:
    headers: dict[str, str] = {}
    for k, v in request.headers.items():
        lk = k.lower()
        if lk in HOP_BY_HOP_HEADERS or lk in ("authorization", "x-api-key"):
            continue
        headers[k] = v
    headers["authorization"] = f"Bearer {api_key}"
    if is_openrouter:
        headers.setdefault("http-referer", "https://github.com/volkantasci/local-to-colab")
        headers.setdefault("x-title", "local-to-colab-qwen4")
    else:
        headers["x-api-key"] = api_key
    return headers


def _filter_response_headers(upstream_headers: httpx.Headers) -> dict[str, str]:
    return {
        k: v
        for k, v in upstream_headers.items()
        if k.lower() not in HOP_BY_HOP_HEADERS
    }


def rewrite_payload_for_openrouter(
    raw_body: bytes,
    *,
    path: str,
    model: str,
    reasoning_effort: str = DEFAULT_OPENROUTER_REASONING,
) -> bytes:
    """Rewrite a local Qwen 4 inference payload cleanly for OpenRouter (`qwen/qwen4-35b-a3b`)."""
    if not raw_body:
        return raw_body
    try:
        data = json.loads(raw_body)
    except json.JSONDecodeError:
        return raw_body
    if not isinstance(data, dict):
        return raw_body

    data = dict(data)
    data["model"] = model
    # Remove llama.cpp-specific kwargs that OpenRouter providers may reject
    data.pop("chat_template_kwargs", None)

    clean_path = path.lstrip("/").lower()
    effort = (reasoning_effort or "").strip().lower()
    if clean_path == "v1/chat/completions" and effort in ("low", "medium", "high", "xhigh"):
        if "reasoning" not in data:
            # OpenRouter accepts {"reasoning": {"effort": "high" | "medium" | "low"}}
            or_effort = "high" if effort == "xhigh" else effort
            data["reasoning"] = {"effort": or_effort}

    return json.dumps(data, ensure_ascii=False).encode("utf-8")


def _can_fallback_path(full_path: str) -> bool:
    clean = full_path.lstrip("/").lower()
    if clean in ("health", "admin/config", "bridge/status"):
        return False
    return clean.startswith("v1/")


def _build_stream_or_plain_response(
    upstream_resp: httpx.Response,
    *,
    route_name: str,
    fallback_reason: str = "",
) -> Response:
    content_type = upstream_resp.headers.get("content-type", "application/octet-stream")
    resp_headers = _filter_response_headers(upstream_resp.headers)
    resp_headers["X-Qwen4-Route"] = route_name
    if fallback_reason:
        resp_headers["X-Qwen4-Fallback-Reason"] = fallback_reason[:120]

    if "text/event-stream" in content_type.lower():
        resp_headers["Cache-Control"] = "no-cache"
        resp_headers["X-Accel-Buffering"] = "no"

        async def _stream_body(resp: httpx.Response = upstream_resp) -> AsyncIterator[bytes]:
            try:
                if resp.is_stream_consumed:
                    if resp.content:
                        yield resp.content
                else:
                    async for chunk in resp.aiter_raw():
                        if chunk:
                            yield chunk
            finally:
                await resp.aclose()

        return StreamingResponse(
            _stream_body(),
            status_code=upstream_resp.status_code,
            headers=resp_headers,
            media_type=content_type,
        )

    # Note: callers using this helper for non-SSE must already have read the body!
    return Response(
        content=upstream_resp.content,
        status_code=upstream_resp.status_code,
        headers=resp_headers,
        media_type=content_type,
    )


def create_bridge_app(
    env_path: Path = DEFAULT_ENV_FILE,
    *,
    bridge_url: str | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    request_timeout: float = 600.0,
) -> FastAPI:
    resolver = DynamicEnvTargetResolver(env_path)
    resolved_bridge_url = bridge_url or bridge_base_url(env_path)
    state: dict[str, Any] = {
        "client": None,
        "colab_down_until": 0.0,
        "colab_down_gen": 0,
        "last_route": "",
        "last_fallback_reason": "",
    }

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        timeout = httpx.Timeout(connect=8.0, read=request_timeout, write=120.0, pool=30.0)
        client = httpx.AsyncClient(
            timeout=timeout,
            follow_redirects=False,
            transport=transport,
        )
        state["client"] = client
        try:
            yield
        finally:
            await client.aclose()
            state["client"] = None

    app = FastAPI(title="Qwen4 Local Loopback Bridge", lifespan=lifespan)

    def _cooldown_remaining(target: UpstreamTarget) -> float:
        # Reset negative cache immediately whenever `.env` changes (e.g. `qwen4-worker up`)
        if state["colab_down_gen"] != target.env_generation:
            state["colab_down_until"] = 0.0
            state["colab_down_gen"] = target.env_generation
        return max(0.0, state["colab_down_until"] - time.monotonic())

    @app.get("/bridge/status")
    async def bridge_status() -> Response:
        target = resolver.get_target()
        cooldown = _cooldown_remaining(target)
        if target.configured and cooldown <= 0.0:
            active_route = "colab"
        elif target.openrouter_ready:
            active_route = "openrouter"
        elif target.configured:
            active_route = "colab_cooldown"
        else:
            active_route = "unconfigured"

        return JSONResponse(
            content={
                "status": "ok",
                "bridge_url": resolved_bridge_url,
                "active_route": active_route,
                "last_route": state["last_route"],
                "last_fallback_reason": state["last_fallback_reason"],
                "upstream_configured": target.configured,
                "colab_configured": target.configured,
                "upstream_base_url": target.base_url if target.configured else "",
                "colab_cooldown_remaining_s": round(cooldown, 1),
                "openrouter_fallback_enabled": target.fallback_enabled,
                "openrouter_key_configured": target.openrouter_ready,
                "openrouter_model": target.openrouter_model,
                "openrouter_reasoning": target.openrouter_reasoning,
                "served_model": target.served_model,
                "profile": target.profile,
                "env_file": str(env_path),
            }
        )

    async def _forward_to_openrouter(
        client: httpx.AsyncClient,
        target: UpstreamTarget,
        full_path: str,
        request: Request,
        raw_body: bytes,
        reason: str,
    ) -> Response:
        or_url = f"{target.openrouter_base_url}/{full_path.lstrip('/')}"
        if request.url.query:
            or_url = f"{or_url}?{request.url.query}"
        is_json = "application/json" in request.headers.get("content-type", "").lower()
        or_body = (
            rewrite_payload_for_openrouter(
                raw_body,
                path=full_path,
                model=target.openrouter_model,
                reasoning_effort=target.openrouter_reasoning,
            )
            if is_json and raw_body
            else raw_body
        )
        or_headers = _filter_request_headers(request, target.openrouter_api_key, is_openrouter=True)
        logger.warning(
            "[FALLBACK -> OpenRouter] path=/%s model=%s reasoning=%s reason=%s",
            full_path.lstrip("/"),
            target.openrouter_model,
            target.openrouter_reasoning,
            reason,
        )
        try:
            or_req = client.build_request(
                request.method,
                or_url,
                headers=or_headers,
                content=or_body,
            )
            or_resp = await client.send(or_req, stream=True)
        except httpx.HTTPError as exc:
            return JSONResponse(
                status_code=502,
                content={
                    "error": {
                        "type": "openrouter_fallback_unreachable",
                        "message": f"Colab unavailable ({reason}) and OpenRouter fallback failed ({type(exc).__name__}: {exc}).",
                    }
                },
            )

        state["last_route"] = "openrouter"
        state["last_fallback_reason"] = reason
        ct = or_resp.headers.get("content-type", "application/octet-stream")
        if "text/event-stream" in ct.lower():
            return _build_stream_or_plain_response(or_resp, route_name="openrouter", fallback_reason=reason)
        await or_resp.aread()
        await or_resp.aclose()
        return _build_stream_or_plain_response(or_resp, route_name="openrouter", fallback_reason=reason)

    @app.api_route("/{full_path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS"])
    async def forward_request(full_path: str, request: Request) -> Response:
        target = resolver.get_target()
        client: httpx.AsyncClient | None = state.get("client")
        if client is None:
            return JSONResponse(
                status_code=503,
                content={"error": {"type": "bridge_not_ready", "message": "Bridge HTTP client not initialized."}},
            )

        raw_body = await request.body()
        can_fb = target.openrouter_ready and _can_fallback_path(full_path)
        cooldown = _cooldown_remaining(target)

        if not target.configured:
            if can_fb:
                return await _forward_to_openrouter(client, target, full_path, request, raw_body, "colab_unconfigured")
            return JSONResponse(
                status_code=503,
                content={
                    "error": {
                        "type": "bridge_upstream_unconfigured",
                        "message": (
                            "Colab Qwen 4 endpoint is not configured in .env. "
                            "Start it with `qwen4-worker up` (or configure OPENROUTER_API_KEY for automatic fallback)."
                        ),
                    }
                },
            )

        # If Colab recently failed and is in short cooldown, go straight to OpenRouter without blocking
        if can_fb and cooldown > 0.0:
            return await _forward_to_openrouter(
                client,
                target,
                full_path,
                request,
                raw_body,
                state["last_fallback_reason"] or "colab_cooldown",
            )

        url = f"{target.base_url}/{full_path.lstrip('/')}"
        if request.url.query:
            url = f"{url}?{request.url.query}"
        headers = _filter_request_headers(request, target.api_key, is_openrouter=False)

        try:
            req = client.build_request(
                request.method,
                url,
                headers=headers,
                content=raw_body,
            )
            upstream_resp = await client.send(req, stream=True)
        except httpx.HTTPError as exc:
            reason = f"colab_{type(exc).__name__}"
            if target.probe_ttl_seconds > 0:
                state["colab_down_until"] = time.monotonic() + target.probe_ttl_seconds
                state["colab_down_gen"] = target.env_generation
            if can_fb:
                return await _forward_to_openrouter(client, target, full_path, request, raw_body, reason)
            return JSONResponse(
                status_code=502,
                content={
                    "error": {
                        "type": "bridge_upstream_unreachable",
                        "message": (
                            f"Colab upstream unreachable ({type(exc).__name__}: {exc}). "
                            "Check `qwen4-worker status`, or run `qwen4-worker reconnect` / `qwen4-worker up`."
                        ),
                    }
                },
            )

        # Detect Cloudflare tunnel-down (530) or backend-down gateway errors -> seamless failover
        if can_fb and upstream_resp.status_code in COLAB_GATEWAY_DOWN_CODES:
            reason = f"colab_http_{upstream_resp.status_code}"
            await upstream_resp.aclose()
            if target.probe_ttl_seconds > 0:
                state["colab_down_until"] = time.monotonic() + target.probe_ttl_seconds
                state["colab_down_gen"] = target.env_generation
            return await _forward_to_openrouter(client, target, full_path, request, raw_body, reason)

        # Colab answered normally -> reset cooldown & mark primary route active
        state["colab_down_until"] = 0.0
        state["last_route"] = "colab"
        state["last_fallback_reason"] = ""

        content_type = upstream_resp.headers.get("content-type", "application/octet-stream")
        if "text/event-stream" in content_type.lower():
            return _build_stream_or_plain_response(upstream_resp, route_name="colab")

        await upstream_resp.aread()
        await upstream_resp.aclose()
        return _build_stream_or_plain_response(upstream_resp, route_name="colab")

    return app


def _pid_is_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _pid_looks_like_bridge(pid: int) -> bool:
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return False
    cmdline = raw.replace(b"\0", b" ").decode("utf-8", errors="ignore")
    return "local_bridge.py" in cmdline and "serve" in cmdline


def read_bridge_pid(pid_file: Path = BRIDGE_PID_FILE) -> int | None:
    if not pid_file.exists():
        return None
    try:
        pid = int(pid_file.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None
    if pid > 0 and _pid_is_alive(pid) and _pid_looks_like_bridge(pid):
        return pid
    try:
        pid_file.unlink()
    except OSError:
        pass
    return None


def fetch_bridge_status(url: str, *, timeout: float = 2.0) -> dict[str, Any] | None:
    try:
        req = urllib.request.Request(
            f"{url.rstrip('/')}/bridge/status",
            headers={"User-Agent": "qwen4-bridge-check/1.0"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status == 200:
                return json.loads(resp.read().decode("utf-8", errors="replace"))
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError, json.JSONDecodeError):
        return None
    return None


def start_bridge_daemon(
    env_path: Path = DEFAULT_ENV_FILE,
    *,
    host: str | None = None,
    port: int | None = None,
    quiet: bool = False,
) -> dict[str, Any]:
    eff_host, eff_port = resolve_bridge_endpoint(env_path)
    if host:
        eff_host = host
    if port is not None:
        eff_port = int(port)
    if eff_host.lower() not in LOOPBACK_HOSTS:
        raise ValueError(f"Refusing to bind local bridge to non-loopback host {eff_host!r}.")
    url = f"http://{eff_host}:{eff_port}"

    existing_status = fetch_bridge_status(url, timeout=1.5)
    existing_pid = read_bridge_pid()
    if existing_status is not None:
        if not quiet:
            print(
                f"[bridge] Already running at {url} "
                f"(pid={existing_pid or 'external'}, upstream={existing_status.get('upstream_base_url') or 'unconfigured'})"
            )
        return {"ok": True, "url": url, "pid": existing_pid, "status": existing_status, "started": False}

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--env-file",
        str(env_path),
        "serve",
        "--host",
        eff_host,
        "--port",
        str(eff_port),
    ]
    with BRIDGE_LOG_FILE.open("a", encoding="utf-8") as log_fh:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            cwd=str(ROOT_DIR),
        )
    BRIDGE_PID_FILE.write_text(str(proc.pid), encoding="utf-8")

    deadline = time.monotonic() + 8.0
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            break
        st = fetch_bridge_status(url, timeout=1.0)
        if st is not None:
            if not quiet:
                print(
                    f"[bridge] Started local loopback bridge at {url} "
                    f"(pid={proc.pid}, upstream={st.get('upstream_base_url') or 'unconfigured'})"
                )
            return {"ok": True, "url": url, "pid": proc.pid, "status": st, "started": True}
        time.sleep(0.2)

    tail = ""
    if BRIDGE_LOG_FILE.exists():
        tail = BRIDGE_LOG_FILE.read_text(encoding="utf-8", errors="ignore")[-800:]
    if not quiet:
        print(f"[bridge][ERROR] Failed to start bridge at {url}. Log tail:\n{tail}", file=sys.stderr)
    return {"ok": False, "url": url, "pid": proc.pid, "error": tail or "startup timeout", "started": False}


def stop_bridge_daemon(*, quiet: bool = False) -> bool:
    pid = read_bridge_pid()
    if pid is None:
        if not quiet:
            print("[bridge] Local loopback bridge is not running.")
        return False
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    for _ in range(30):
        if not _pid_is_alive(pid):
            break
        time.sleep(0.1)
    if _pid_is_alive(pid):
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    try:
        BRIDGE_PID_FILE.unlink()
    except OSError:
        pass
    if not quiet:
        print(f"[bridge] Stopped local loopback bridge (pid={pid}).")
    return True


def ensure_bridge_running(env_path: Path = DEFAULT_ENV_FILE, *, quiet: bool = False) -> dict[str, Any]:
    """Ensure the fixed local loopback bridge is running; never raises on failure."""
    try:
        return start_bridge_daemon(env_path, quiet=quiet)
    except Exception as exc:
        if not quiet:
            print(f"[bridge][WARN] Could not ensure local bridge: {exc}", file=sys.stderr)
        return {"ok": False, "error": str(exc)}


def main() -> int:
    parser = argparse.ArgumentParser(description="Fixed local loopback bridge to Colab Qwen 4 (+ OpenRouter failover)")
    parser.add_argument("--env-file", type=Path, default=DEFAULT_ENV_FILE, help="Path to orchestrator .env")
    sub = parser.add_subparsers(dest="action", required=True)

    p_start = sub.add_parser("start", help="Start the local loopback bridge daemon")
    p_start.add_argument("--host", default=None, help="Bind host (loopback only; default: 127.0.0.1)")
    p_start.add_argument("--port", type=int, default=None, help="Bind port (default: LOCAL_BRIDGE_PORT or 4141)")

    sub.add_parser("stop", help="Stop the local loopback bridge daemon")

    p_restart = sub.add_parser("restart", help="Restart the local loopback bridge daemon")
    p_restart.add_argument("--host", default=None)
    p_restart.add_argument("--port", type=int, default=None)

    sub.add_parser("status", help="Show local loopback bridge status, Colab upstream, and OpenRouter failover state")

    p_serve = sub.add_parser("serve", help="Run the bridge in the foreground")
    p_serve.add_argument("--host", default=None)
    p_serve.add_argument("--port", type=int, default=None)

    args = parser.parse_args()
    env_path = Path(args.env_file)

    if args.action == "start":
        res = start_bridge_daemon(env_path, host=args.host, port=args.port)
        return 0 if res.get("ok") else 1

    if args.action == "stop":
        stop_bridge_daemon()
        return 0

    if args.action == "restart":
        stop_bridge_daemon(quiet=True)
        res = start_bridge_daemon(env_path, host=args.host, port=args.port)
        return 0 if res.get("ok") else 1

    if args.action == "status":
        url = bridge_base_url(env_path)
        pid = read_bridge_pid()
        st = fetch_bridge_status(url)
        if st:
            or_enabled = st.get("openrouter_fallback_enabled", False)
            or_key = st.get("openrouter_key_configured", False)
            or_summary = (
                f"READY ({st.get('openrouter_model')}, reasoning={st.get('openrouter_reasoning')})"
                if (or_enabled and or_key)
                else (
                    f"ENABLED (OpenCode native account; add OPENROUTER_API_KEY in .env for mid-session bridge failover)"
                    if or_enabled
                    else "DISABLED"
                )
            )
            print(f"Bridge      : RUNNING at {url} (pid={pid or 'external'})")
            print(f"Active Route: {st.get('active_route', 'unknown')}" + (f" (last={st.get('last_route')})" if st.get("last_route") else ""))
            print(f"Colab       : {st.get('upstream_base_url') or '(not configured — run qwen4-worker up)'}")
            print(f"OpenRouter  : {or_summary}")
            print(f"Model       : {st.get('served_model')} (profile={st.get('profile')})")
            print(f"OpenAI URL  : {url}/v1")
            print(f"Anthropic   : {url}")
            return 0
        print(f"Bridge      : STOPPED (expected {url})")
        print("Start with  : qwen4-worker bridge start")
        return 1

    if args.action == "serve":
        import uvicorn

        host, port = resolve_bridge_endpoint(env_path)
        if args.host:
            host = args.host
        if args.port is not None:
            port = int(args.port)
        if host.lower() not in LOOPBACK_HOSTS:
            raise SystemExit(f"Refusing to bind local bridge to non-loopback host {host!r}.")
        app = create_bridge_app(env_path, bridge_url=f"http://{host}:{port}")
        uvicorn.run(app, host=host, port=port, log_level="warning")
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
