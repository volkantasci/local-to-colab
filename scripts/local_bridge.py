#!/usr/bin/env python3
"""
Fixed Local Loopback Bridge for Colab Qwen 4 (`qwen4-worker bridge`).

Exposes a permanent loopback URL (default: http://127.0.0.1:4141) so local harnesses
(OpenCode, Antigravity, Claude Code, curl, scripts) never need to update their baseURL
or API key when Cloudflare Quick Tunnel URLs rotate across `qwen4-worker up` / `reconnect`.

How it works:
  - Strictly binds to loopback (`127.0.0.1` / `localhost` / `::1`) so it is never exposed on LAN.
  - Watches `.env` mtime/size on every request and hot-reloads `COLAB_API_BASE_URL` and
    `COLAB_API_KEY` automatically with zero restart.
  - Injects the current `COLAB_API_KEY` (`Authorization: Bearer` + `x-api-key`) upstream.
  - Streams SSE responses (`/v1/chat/completions`, `/v1/messages`) with zero buffering.
  - Exposes `GET /bridge/status` (redacted; never exposes `COLAB_API_KEY`).
"""

from __future__ import annotations

import argparse
import json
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

sys.path.insert(0, str(SCRIPT_DIR))
import colab_config  # noqa: E402


@dataclass
class UpstreamTarget:
    base_url: str
    api_key: str
    served_model: str
    profile: str
    configured: bool


class DynamicEnvTargetResolver:
    """Reloads Colab upstream URL & API key from `.env` whenever the file changes."""

    def __init__(self, env_path: Path) -> None:
        self.env_path = env_path
        self._cached_stat: tuple[int, int] | None = None
        self._cached_target: UpstreamTarget | None = None

    def get_target(self) -> UpstreamTarget:
        stat_key: tuple[int, int] | None = None
        try:
            st = self.env_path.stat()
            stat_key = (st.st_mtime_ns, st.st_size)
        except OSError:
            stat_key = None

        if self._cached_target is not None and stat_key == self._cached_stat:
            return self._cached_target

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
        target = UpstreamTarget(
            base_url=base_url,
            api_key=api_key,
            served_model=served_model,
            profile=profile,
            configured=configured,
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


def _filter_request_headers(request: Request, api_key: str) -> dict[str, str]:
    headers: dict[str, str] = {}
    for k, v in request.headers.items():
        lk = k.lower()
        if lk in HOP_BY_HOP_HEADERS or lk in ("authorization", "x-api-key"):
            continue
        headers[k] = v
    headers["authorization"] = f"Bearer {api_key}"
    headers["x-api-key"] = api_key
    return headers


def _filter_response_headers(upstream_headers: httpx.Headers) -> dict[str, str]:
    return {
        k: v
        for k, v in upstream_headers.items()
        if k.lower() not in HOP_BY_HOP_HEADERS
    }


def create_bridge_app(
    env_path: Path = DEFAULT_ENV_FILE,
    *,
    bridge_url: str | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    request_timeout: float = 600.0,
) -> FastAPI:
    resolver = DynamicEnvTargetResolver(env_path)
    resolved_bridge_url = bridge_url or bridge_base_url(env_path)
    state: dict[str, Any] = {"client": None}

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        timeout = httpx.Timeout(connect=20.0, read=request_timeout, write=120.0, pool=30.0)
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

    @app.get("/bridge/status")
    async def bridge_status() -> Response:
        target = resolver.get_target()
        return JSONResponse(
            content={
                "status": "ok",
                "bridge_url": resolved_bridge_url,
                "upstream_configured": target.configured,
                "upstream_base_url": target.base_url if target.configured else "",
                "served_model": target.served_model,
                "profile": target.profile,
                "env_file": str(env_path),
            }
        )

    @app.api_route("/{full_path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS"])
    async def forward_request(full_path: str, request: Request) -> Response:
        target = resolver.get_target()
        if not target.configured:
            return JSONResponse(
                status_code=503,
                content={
                    "error": {
                        "type": "bridge_upstream_unconfigured",
                        "message": (
                            "Colab Qwen 4 endpoint is not configured in .env. "
                            "Start it with `qwen4-worker up`."
                        ),
                    }
                },
            )

        client: httpx.AsyncClient | None = state.get("client")
        if client is None:
            return JSONResponse(
                status_code=503,
                content={"error": {"type": "bridge_not_ready", "message": "Bridge HTTP client not initialized."}},
            )

        url = f"{target.base_url}/{full_path.lstrip('/')}"
        if request.url.query:
            url = f"{url}?{request.url.query}"

        raw_body = await request.body()
        headers = _filter_request_headers(request, target.api_key)

        try:
            req = client.build_request(
                request.method,
                url,
                headers=headers,
                content=raw_body,
            )
            upstream_resp = await client.send(req, stream=True)
        except httpx.HTTPError as exc:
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

        content_type = upstream_resp.headers.get("content-type", "application/octet-stream")
        if "text/event-stream" in content_type.lower():
            resp_headers = _filter_response_headers(upstream_resp.headers)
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

        body_bytes = await upstream_resp.aread()
        await upstream_resp.aclose()
        return Response(
            content=body_bytes,
            status_code=upstream_resp.status_code,
            headers=_filter_response_headers(upstream_resp.headers),
            media_type=content_type,
        )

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
    parser = argparse.ArgumentParser(description="Fixed local loopback bridge to Colab Qwen 4")
    parser.add_argument("--env-file", type=Path, default=DEFAULT_ENV_FILE, help="Path to orchestrator .env")
    sub = parser.add_subparsers(dest="action", required=True)

    p_start = sub.add_parser("start", help="Start the local loopback bridge daemon")
    p_start.add_argument("--host", default=None, help="Bind host (loopback only; default: 127.0.0.1)")
    p_start.add_argument("--port", type=int, default=None, help="Bind port (default: LOCAL_BRIDGE_PORT or 4141)")

    sub.add_parser("stop", help="Stop the local loopback bridge daemon")

    p_restart = sub.add_parser("restart", help="Restart the local loopback bridge daemon")
    p_restart.add_argument("--host", default=None)
    p_restart.add_argument("--port", type=int, default=None)

    sub.add_parser("status", help="Show local loopback bridge status and current Colab upstream")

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
            print(f"Bridge      : RUNNING at {url} (pid={pid or 'external'})")
            print(f"Upstream    : {st.get('upstream_base_url') or '(not configured — run qwen4-worker up)'}")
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
