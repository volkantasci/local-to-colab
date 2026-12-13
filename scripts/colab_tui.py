#!/usr/bin/env python3
"""
Qwen 4 Colab Studio — Bulletproof Interactive Terminal UI (Textual).

Launch from ANY project directory via:
  - `qwen4-worker tui`
  - `qwen4-worker config`
  - `make colab-tui`

Guarantees:
  - Graceful recovery even if `.env` contains manually corrupted values.
  - Zero invalid numeric input crashes (validated dropdowns + sanitized session input).
  - Live hardware guards: disables incompatible vLLM FP8 on <80GB GPUs, flags VRAM OOM
    and Free-T4 host RAM hazards, blocks OOM launches, and offers 1-click Auto-Fix [Ctrl+F].
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

from textual import on
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Container, Horizontal, ScrollableContainer, Vertical
from textual.widgets import Button, Footer, Header, Input, Label, ProgressBar, Select, Static, Switch

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))

import colab_config  # noqa: E402

# Distinct GPU target selector (removes A100 40GB vs A100 80GB ambiguity)
GPU_TARGET_OPTIONS: list[tuple[str, str]] = [
    ("T4 — 16 GB VRAM (Free Tier)", "T4"),
    ("L4 — 24 GB VRAM (Pro · Sweet Spot ★)", "L4"),
    ("A100 40GB — 40 GB VRAM (Pro · High Speed)", "A100-40GB"),
    ("A100 80GB — 80 GB VRAM (Pro+/Ultra · Max Quality)", "A100-80GB"),
    ("H100 80GB — 80 GB VRAM (Enterprise · Fastest)", "H100"),
]

GPU_TARGET_META: dict[str, tuple[str, bool, str]] = {
    "T4": ("T4", False, "free-t4-16gb"),
    "L4": ("L4", False, "pro-l4-24gb"),
    "A100-40GB": ("A100", False, "pro-a100-40gb"),
    "A100-80GB": ("A100", True, "ultra-a100-80gb"),
    "H100": ("H100", True, "ultra-a100-80gb"),
}

MODEL_OPTIONS: list[tuple[str, str]] = [
    ("Qwen4 base (Unsloth)", "base"),
    ("Fable5 Coding Distilled", "fable5"),
]

# Fable5 currently ships L4/A100 profiles; T4 falls back to the base model.
FABLE5_PROFILE_BY_GPU: dict[str, str] = {
    "L4": "fable5-l4-24gb",
    "A100-40GB": "fable5-a100-40gb",
    "A100-80GB": "fable5-a100-80gb",
    "H100": "fable5-a100-80gb",
}

CTX_OPTIONS: list[tuple[str, int]] = [
    ("32K  (32,768 tokens)", 32768),
    ("64K  (65,536 tokens)", 65536),
    ("96K  (98,304 tokens)", 98304),
    ("128K (131,072 tokens · L4/A100 ★)", 131072),
    ("192K (196,608 tokens)", 196608),
    ("256K (262,144 tokens · 80GB)", 262144),
]

PARALLEL_OPTIONS: list[tuple[str, int]] = [
    ("1 slot  (single worker)", 1),
    ("2 slots (unified KV · parallel ★)", 2),
    ("4 slots (80GB heavy batch)", 4),
]

LAZY_OPTIONS: list[tuple[str, str]] = [
    ("off  — Pin Engram in Host RAM (L4/A100 fast ★)", "off"),
    ("on   — Stream Engram from SSD (Free T4 12GB RAM)", "on"),
    ("auto — Lazy only for >4GB tensors", "auto"),
]

KV_OPTIONS: list[tuple[str, str]] = [
    ("q8_0 — Recommended balance ★", "q8_0"),
    ("q4_0 — Lowest KV VRAM", "q4_0"),
    ("f16  — Uncompressed KV", "f16"),
]

REASONING_OPTIONS: list[tuple[str, str]] = [
    ("low   — Fast Supervisor->Worker ★ (2-3x faster)", "low"),
    ("high  — Deep reasoning (hard architecture/debug)", "high"),
    ("xhigh — Maximum thinking depth", "xhigh"),
    ("off   — Disable thinking completely", "off"),
    ("auto  — Model default", "auto"),
]

MTP_DRAFT_OPTIONS: list[tuple[str, int]] = [
    ("2 tokens", 2),
    ("3 tokens ★ (optimal)", 3),
    ("4 tokens", 4),
]

BATCH_OPTIONS: list[tuple[str, int]] = [
    ("512", 512),
    ("1024", 1024),
    ("2048 ★", 2048),
    ("4096", 4096),
]

UBATCH_OPTIONS: list[tuple[str, int]] = [
    ("256  (ultra-low VRAM)", 256),
    ("512  ★ (L4 + MTP safe)", 512),
    ("1024 (A100 / H100 fast prefill)", 1024),
]

TEMP_OPTIONS: list[tuple[str, str]] = [
    ("0.0 (deterministic)", "0.0"),
    ("0.3 (strict)", "0.3"),
    ("0.6 (balanced)", "0.6"),
    ("0.7 (Qwen4 non-thinking)", "0.7"),
    ("1.0 ★ (Qwen4 thinking default)", "1.0"),
]

PENALTY_OPTIONS: list[tuple[str, str]] = [
    ("0.0 ★ (default)", "0.0"),
    ("0.2 (mild anti-loop)", "0.2"),
    ("0.5 (moderate)", "0.5"),
    ("1.0 (strong)", "1.0"),
    ("1.5 (non-thinking)", "1.5"),
]

IDLE_TIMEOUT_OPTIONS: list[tuple[str, int]] = [
    ("0 min   — Disabled (manual stop)", 0),
    ("15 min  — Aggressive auto-stop", 15),
    ("30 min  — Standard auto-stop", 30),
    ("45 min  ★ Recommended auto-stop", 45),
    ("60 min  — 1 hour idle limit", 60),
    ("90 min  — Long session", 90),
    ("120 min — 2 hour idle limit", 120),
]


def _quant_options(model: str = "base") -> list[tuple[str, str]]:
    prefix = "F5-" if model == "fable5" else "UD-"
    return [
        (f"{name:<11}  {info['weights_gb']:>5.2f} GB  ·  {info['tier_hint']}", name)
        for name, info in colab_config.QUANT_CATALOG.items()
        if name.startswith(prefix)
    ]


def _cfg_to_model(cfg: colab_config.EffectiveColabConfig) -> str:
    return "fable5" if str(cfg.profile).startswith("fable5-") else "base"


def _profile_for(gpu_target: str, model: str) -> str:
    base = GPU_TARGET_META.get(gpu_target, ("L4", False, "pro-l4-24gb"))[2]
    if model == "fable5":
        return FABLE5_PROFILE_BY_GPU.get(gpu_target, base)
    return base


def _nearest_option(value: Any, options: list[tuple[str, Any]]) -> Any:
    valid = [v for _, v in options]
    if value in valid:
        return value
    if isinstance(value, (int, float)) and all(isinstance(v, (int, float)) for v in valid):
        return min(valid, key=lambda v: abs(v - value))
    return valid[0]


def _nearest_float_str(value: float, options: list[tuple[str, str]]) -> str:
    valid = [v for _, v in options]
    return min(valid, key=lambda s: abs(float(s) - value))


def _cfg_to_gpu_target(cfg: colab_config.EffectiveColabConfig) -> str:
    g = cfg.gpu.upper()
    if g == "T4":
        return "T4"
    if g == "H100":
        return "H100"
    if g == "A100":
        return "A100-80GB" if (cfg.high_mem or cfg.profile == "ultra-a100-80gb") else "A100-40GB"
    return "L4"


class Qwen4ConfigApp(App[str | None]):
    """Bulletproof, modern Textual dashboard for configuring Colab Qwen 4."""

    TITLE = "QWEN 4 COLAB STUDIO"
    SUB_TITLE = "Bulletproof GPU, Quantization, MTP & Context Configurator"

    CSS = """
    Screen {
        background: #0d1117;
        color: #e6edf3;
    }

    Header {
        background: #161b22;
        color: #58a6ff;
        text-style: bold;
    }

    Footer {
        background: #161b22;
    }

    #root-scroll {
        height: 1fr;
        padding: 1 2;
    }

    #preset-strip {
        height: auto;
        width: 100%;
        padding: 0 0 1 0;
        align-horizontal: center;
    }

    #preset-strip > Button {
        margin: 0 1;
        min-width: 18;
        height: 3;
        border: tall #30363d;
        background: #161b22;
        color: #c9d1d9;
    }

    #preset-strip > Button.preset-active {
        background: #1f6feb;
        color: #ffffff;
        text-style: bold;
        border: tall #58a6ff;
    }

    #dashboard-strip {
        height: auto;
        width: 100%;
        margin-bottom: 1;
    }

    .dash-card {
        width: 1fr;
        height: auto;
        background: #161b22;
        border: round #30363d;
        border-title-color: #58a6ff;
        border-title-style: bold;
        padding: 1 2;
        margin: 0 1 0 0;
    }

    #vram-card.safe {
        border: round #2ea043;
        border-title-color: #3fb950;
    }

    #vram-card.tight {
        border: round #d29922;
        border-title-color: #e3b341;
    }

    #vram-card.oom {
        border: round #f85149;
        border-title-color: #ff7b72;
    }

    #vram-headline {
        text-style: bold;
    }

    #vram-bar {
        margin: 1 0;
        width: 100%;
    }

    #vram-detail {
        color: #8b949e;
    }

    #vram-warning {
        color: #ff7b72;
        text-style: bold;
        margin-top: 1;
    }

    #speed-headline {
        color: #39c5cf;
        text-style: bold;
    }

    #speed-meta {
        color: #c9d1d9;
        margin-top: 1;
    }

    #workspace-meta {
        color: #8b949e;
        margin-top: 1;
    }

    #config-columns {
        height: auto;
        width: 100%;
    }

    .cfg-card {
        width: 1fr;
        height: auto;
        background: #161b22;
        border: round #30363d;
        border-title-color: #79c0ff;
        border-title-style: bold;
        padding: 1 2;
        margin: 0 1 1 0;
    }

    .field-label {
        margin-top: 1;
        color: #8b949e;
    }

    Select {
        margin-top: 0;
    }

    .switch-row {
        height: auto;
        width: 100%;
        align-vertical: middle;
        margin-top: 1;
        padding: 0 1;
        background: #0d1117;
        border: round #21262d;
    }

    .switch-row > Label {
        width: 1fr;
        color: #e6edf3;
    }

    .two-col {
        height: auto;
        width: 100%;
        margin-top: 1;
    }

    .two-col-item {
        width: 1fr;
        height: auto;
        margin-right: 1;
    }

    #bottom-dock {
        height: auto;
        width: 100%;
        background: #161b22;
        border-top: solid #30363d;
        padding: 1 2 0 2;
    }

    #cli-box {
        height: auto;
        width: 100%;
        background: #0b0f14;
        border: round #30363d;
        border-title-color: #8b949e;
        padding: 0 2;
        margin: 0 0 1 0;
        color: #79c0ff;
    }

    #status-banner {
        height: auto;
        width: 100%;
        padding: 0 1;
        margin-bottom: 1;
        color: #3fb950;
        text-style: bold;
    }

    #status-banner.warn {
        color: #e3b341;
    }

    #status-banner.error {
        color: #ff7b72;
    }

    #actions-dock, #lifecycle-dock {
        height: auto;
        width: 100%;
        align-horizontal: center;
        padding-bottom: 1;
    }

    #actions-dock > Button, #lifecycle-dock > Button {
        margin: 0 1;
        min-width: 16;
    }
    """

    BINDINGS = [
        Binding("ctrl+s", "save_config", "Save .env", show=True),
        Binding("ctrl+a", "apply_live", "Apply Live", show=True),
        Binding("ctrl+u", "save_and_launch", "Launch", show=True),
        Binding("ctrl+t", "reconnect_tunnel", "Reconnect", show=True),
        Binding("ctrl+x", "stop_all", "Stop All", show=True),
        Binding("ctrl+f", "auto_fix", "Auto-Fix", show=True),
        Binding("ctrl+r", "reset_profile", "Reset", show=True),
        Binding("q", "quit_app", "Quit", show=True),
    ]

    def __init__(self, env_path: Path = colab_config.DEFAULT_ENV_PATH) -> None:
        super().__init__()
        self.env_path = env_path
        self._suppress_events = False
        self.cfg, self._startup_warning = colab_config.resolve_config_safe(env_path=self.env_path)
        self._last_gpu_target = _cfg_to_gpu_target(self.cfg)
        env_raw = colab_config.load_env_file(self.env_path)
        self._workspace_dir = env_raw.get("WORKSPACE_DIR", str(ROOT_DIR))
        raw_guard = str(env_raw.get("COLAB_GUARD_ENABLED", "1")).strip().lower()
        self._guard_enabled = raw_guard not in ("0", "false", "no", "off")
        self._launch_guard = self._guard_enabled
        self._is_launch_safe = True

    def compose(self) -> ComposeResult:
        yield Header(show_clock=False)
        with ScrollableContainer(id="root-scroll"):
            with Horizontal(id="preset-strip"):
                yield Button("Free T4 · 16G", id="preset-t4")
                yield Button("★ Pro L4 · 24G", id="preset-l4")
                yield Button("Pro A100 · 40G", id="preset-a100-40")
                yield Button("Ultra A100 · 80G", id="preset-a100-80")
                yield Button("H100 · 80G FP8", id="preset-h100")

            with Horizontal(id="dashboard-strip"):
                vram_card = Vertical(classes="dash-card", id="vram-card")
                vram_card.border_title = "VRAM & Hardware Guard"
                with vram_card:
                    yield Static("", id="vram-headline")
                    yield ProgressBar(total=100, show_eta=False, id="vram-bar")
                    yield Static("", id="vram-detail")
                    yield Static("", id="vram-warning")

                speed_card = Vertical(classes="dash-card", id="speed-card")
                speed_card.border_title = "Performance & Context"
                with speed_card:
                    yield Static("", id="speed-headline")
                    yield Static("", id="speed-meta")
                    yield Static(f"Workspace: {self._workspace_dir}", id="workspace-meta")

            with Horizontal(id="config-columns"):
                left = Vertical(classes="cfg-card", id="left-pane")
                left.border_title = "1. Hardware, Model & Memory"
                with left:
                    yield Label("Model Family", classes="field-label")
                    yield Select(
                        MODEL_OPTIONS,
                        value=_cfg_to_model(self.cfg),
                        id="sel-model",
                        allow_blank=False,
                    )

                    yield Label("Colab GPU Tier", classes="field-label")
                    yield Select(
                        GPU_TARGET_OPTIONS,
                        value=_cfg_to_gpu_target(self.cfg),
                        id="sel-gpu-target",
                        allow_blank=False,
                    )

                    yield Label("Quantization (GGUF)", classes="field-label")
                    yield Select(
                        _quant_options(_cfg_to_model(self.cfg)),
                        value=_nearest_option(self.cfg.quant, _quant_options(_cfg_to_model(self.cfg))),
                        id="sel-quant",
                        allow_blank=False,
                    )

                    yield Label("Unified Context Window (ctx_size)", classes="field-label")
                    yield Select(
                        CTX_OPTIONS,
                        value=_nearest_option(self.cfg.ctx_size, CTX_OPTIONS),
                        id="sel-ctx",
                        allow_blank=False,
                    )

                    with Horizontal(classes="two-col"):
                        with Vertical(classes="two-col-item"):
                            yield Label("Parallel Slots", classes="field-label")
                            yield Select(
                                PARALLEL_OPTIONS,
                                value=_nearest_option(self.cfg.parallel, PARALLEL_OPTIONS),
                                id="sel-parallel",
                                allow_blank=False,
                            )
                        with Vertical(classes="two-col-item"):
                            yield Label("KV Cache Quant", classes="field-label")
                            yield Select(
                                KV_OPTIONS,
                                value=_nearest_option(self.cfg.cache_kv, KV_OPTIONS),
                                id="sel-kv",
                                allow_blank=False,
                            )

                    yield Label("Engram Table Mode (lazy_mode)", classes="field-label")
                    yield Select(
                        LAZY_OPTIONS,
                        value=_nearest_option(self.cfg.lazy_mode, LAZY_OPTIONS),
                        id="sel-lazy",
                        allow_blank=False,
                    )

                right = Vertical(classes="cfg-card", id="right-pane")
                right.border_title = "2. Speed, Reasoning & Live Controls"
                with right:
                    with Horizontal(classes="switch-row"):
                        yield Label("Built-in MTP Speculative Decoding (~1.7x tok/s)")
                        yield Switch(value=self.cfg.enable_mtp, id="sw-mtp")

                    with Horizontal(classes="two-col"):
                        with Vertical(classes="two-col-item"):
                            yield Label("MTP Draft Tokens", classes="field-label")
                            yield Select(
                                MTP_DRAFT_OPTIONS,
                                value=_nearest_option(self.cfg.mtp_draft_max, MTP_DRAFT_OPTIONS),
                                id="sel-draft-max",
                                allow_blank=False,
                            )
                        with Vertical(classes="two-col-item"):
                            yield Label("Reasoning Effort (Live ★)", classes="field-label")
                            yield Select(
                                REASONING_OPTIONS,
                                value=_nearest_option(self.cfg.reasoning_effort, REASONING_OPTIONS),
                                id="sel-reasoning",
                                allow_blank=False,
                            )

                    with Horizontal(classes="switch-row"):
                        yield Label("Use vLLM FP8 Engine (80GB GPU only)", id="lbl-vllm")
                        yield Switch(value=self.cfg.use_vllm, id="sw-vllm")

                    with Horizontal(classes="switch-row"):
                        yield Label("Host Guard: 10-min keepalive + real idle GPU stop", id="lbl-guard")
                        yield Switch(value=self._guard_enabled, id="sw-guard")

                    with Horizontal(classes="two-col"):
                        with Vertical(classes="two-col-item"):
                            yield Label("Batch Size", classes="field-label")
                            yield Select(
                                BATCH_OPTIONS,
                                value=_nearest_option(self.cfg.batch_size, BATCH_OPTIONS),
                                id="sel-batch",
                                allow_blank=False,
                            )
                        with Vertical(classes="two-col-item"):
                            yield Label("uBatch Size (<= batch)", classes="field-label")
                            yield Select(
                                UBATCH_OPTIONS,
                                value=_nearest_option(self.cfg.ubatch_size, UBATCH_OPTIONS),
                                id="sel-ubatch",
                                allow_blank=False,
                            )

                    with Horizontal(classes="two-col"):
                        with Vertical(classes="two-col-item"):
                            yield Label("Temperature", classes="field-label")
                            yield Select(
                                TEMP_OPTIONS,
                                value=_nearest_float_str(self.cfg.temp, TEMP_OPTIONS),
                                id="sel-temp",
                                allow_blank=False,
                            )
                        with Vertical(classes="two-col-item"):
                            yield Label("Presence Penalty", classes="field-label")
                            yield Select(
                                PENALTY_OPTIONS,
                                value=_nearest_float_str(self.cfg.presence_penalty, PENALTY_OPTIONS),
                                id="sel-pp",
                                allow_blank=False,
                            )

                    with Horizontal(classes="two-col"):
                        with Vertical(classes="two-col-item"):
                            yield Label("Idle Auto-Shutdown (Live ★)", classes="field-label")
                            yield Select(
                                IDLE_TIMEOUT_OPTIONS,
                                value=_nearest_option(self.cfg.idle_timeout_minutes, IDLE_TIMEOUT_OPTIONS),
                                id="sel-idle-timeout",
                                allow_blank=False,
                            )
                        with Vertical(classes="two-col-item"):
                            yield Label("Colab Session Name", classes="field-label")
                            yield Input(
                                value=self.cfg.session,
                                placeholder="qwen4-worker",
                                restrict=r"[A-Za-z0-9_-]*",
                                max_length=40,
                                id="in-session",
                            )

        with Vertical(id="bottom-dock"):
            cli_box = Static("", id="cli-box")
            cli_box.border_title = "Equivalent One-Line CLI Command"
            yield cli_box

            yield Static("", id="status-banner")

            with Horizontal(id="actions-dock"):
                yield Button("Save .env [Ctrl+S]", variant="primary", id="btn-save")
                yield Button("⚡ Apply Live [Ctrl+A]", variant="primary", id="btn-apply-live")
                yield Button("Auto-Fix [Ctrl+F]", variant="warning", id="btn-autofix")
                yield Button("Reset [Ctrl+R]", variant="default", id="btn-reset")

            with Horizontal(id="lifecycle-dock"):
                yield Button("▶ Save & Launch [Ctrl+U]", variant="success", id="btn-launch")
                yield Button("↻ Reconnect Tunnel [Ctrl+T]", variant="default", id="btn-reconnect")
                yield Button("■ Stop Colab & Worker [Ctrl+X]", variant="error", id="btn-stop")
                yield Button("Quit [Q]", variant="default", id="btn-quit")
        yield Footer()

    def on_mount(self) -> None:
        self._sync_widget_constraints()
        self._refresh_dashboard()
        if self._startup_warning:
            self._set_banner(self._startup_warning, level="warn")
            self.notify(self._startup_warning, severity="warning", timeout=6)
        else:
            self._set_banner(f"✓ Ready · Editing {self.env_path}", level="ok")

    def _set_banner(self, msg: str, *, level: str = "ok") -> None:
        banner = self.query_one("#status-banner", Static)
        banner.update(msg)
        banner.set_class(level == "warn", "warn")
        banner.set_class(level == "error", "error")

    def _apply_cfg_to_widgets(self, cfg: colab_config.EffectiveColabConfig) -> None:
        self._suppress_events = True
        self._last_gpu_target = _cfg_to_gpu_target(cfg)
        model = _cfg_to_model(cfg)
        try:
            self.query_one("#sel-model", Select).value = model
            self.query_one("#sel-gpu-target", Select).value = self._last_gpu_target
            quant_sel = self.query_one("#sel-quant", Select)
            quant_options = _quant_options(model)
            quant_sel.set_options(quant_options)
            quant_sel.value = _nearest_option(cfg.quant, quant_options)
            self.query_one("#sel-ctx", Select).value = _nearest_option(cfg.ctx_size, CTX_OPTIONS)
            self.query_one("#sel-parallel", Select).value = _nearest_option(cfg.parallel, PARALLEL_OPTIONS)
            self.query_one("#sel-kv", Select).value = _nearest_option(cfg.cache_kv, KV_OPTIONS)
            self.query_one("#sel-lazy", Select).value = _nearest_option(cfg.lazy_mode, LAZY_OPTIONS)
            self.query_one("#sw-mtp", Switch).value = bool(cfg.enable_mtp)
            self.query_one("#sel-draft-max", Select).value = _nearest_option(cfg.mtp_draft_max, MTP_DRAFT_OPTIONS)
            self.query_one("#sel-reasoning", Select).value = _nearest_option(cfg.reasoning_effort, REASONING_OPTIONS)
            self.query_one("#sw-vllm", Switch).value = bool(cfg.use_vllm)
            self.query_one("#sel-batch", Select).value = _nearest_option(cfg.batch_size, BATCH_OPTIONS)
            self.query_one("#sel-ubatch", Select).value = _nearest_option(cfg.ubatch_size, UBATCH_OPTIONS)
            self.query_one("#sel-temp", Select).value = _nearest_float_str(cfg.temp, TEMP_OPTIONS)
            self.query_one("#sel-pp", Select).value = _nearest_float_str(cfg.presence_penalty, PENALTY_OPTIONS)
            self.query_one("#sel-idle-timeout", Select).value = _nearest_option(
                cfg.idle_timeout_minutes, IDLE_TIMEOUT_OPTIONS
            )
            self.query_one("#in-session", Input).value = cfg.session
            self.cfg = cfg
        finally:
            self._suppress_events = False
        self._sync_widget_constraints()
        self._refresh_dashboard()

    def _apply_preset(self, gpu_target: str, *, use_vllm: bool = False) -> None:
        gpu, high_mem, base_profile = GPU_TARGET_META[gpu_target]
        model = str(self.query_one("#sel-model", Select).value)
        use_vllm = use_vllm and model != "fable5"
        profile = _profile_for(gpu_target, model)
        if model == "fable5" and profile == base_profile and gpu_target == "T4":
            self._set_banner("Fable5 profiles support L4/A100; using the base Qwen4 profile for T4.", level="warn")
        overrides: dict[str, Any] = {
            "profile": profile,
            "gpu": gpu,
            "high_mem": high_mem,
            "use_vllm": use_vllm,
        }
        fresh = colab_config.resolve_config(
            cli_overrides=overrides,
            env_dict={"COLAB_PROFILE": profile},
        )
        fresh.session = self._sanitized_session()
        fresh.idle_timeout_minutes = int(self.query_one("#sel-idle-timeout", Select).value)
        self._apply_cfg_to_widgets(fresh)
        label = f"{gpu_target} ({'vLLM FP8' if use_vllm else fresh.quant})"
        self._set_banner(f"✓ Preset applied: {label}. Press Ctrl+S to save or Ctrl+U to launch.", level="ok")
        self.notify(f"Loaded preset: {label}", timeout=3)

    def _sanitized_session(self) -> str:
        raw = self.query_one("#in-session", Input).value.strip()
        clean = re.sub(r"[^A-Za-z0-9_-]+", "-", raw).strip("-")
        return clean or "qwen4-worker"

    def _guard_on(self) -> bool:
        try:
            return bool(self.query_one("#sw-guard", Switch).value)
        except Exception:
            return self._guard_enabled

    def _env_updates(self, cfg: colab_config.EffectiveColabConfig) -> dict[str, str]:
        updates = cfg.to_env_overrides()
        updates["COLAB_GUARD_ENABLED"] = "1" if self._guard_on() else "0"
        return updates

    def _sync_widget_constraints(self) -> None:
        """Disable physically impossible controls so users cannot break the configuration."""
        gpu_target = str(self.query_one("#sel-gpu-target", Select).value)
        gpu, high_mem, _base_profile = GPU_TARGET_META.get(gpu_target, ("L4", False, "pro-l4-24gb"))
        model = str(self.query_one("#sel-model", Select).value)
        profile = _profile_for(gpu_target, model)
        # Fable5 ships GGUF quants only; vLLM FP8 is base-model-only.
        vllm_allowed = model != "fable5" and colab_config.gpu_supports_vllm_fp8(gpu, high_mem, profile)

        sw_vllm = self.query_one("#sw-vllm", Switch)
        lbl_vllm = self.query_one("#lbl-vllm", Label)
        self._suppress_events = True
        try:
            if not vllm_allowed:
                sw_vllm.value = False
                sw_vllm.disabled = True
                if model == "fable5":
                    lbl_vllm.update("Use vLLM FP8 Engine (locked — Fable5 is GGUF-only)")
                else:
                    lbl_vllm.update(f"Use vLLM FP8 Engine (locked — needs 80GB, not {gpu_target})")
            else:
                sw_vllm.disabled = False
                lbl_vllm.update("Use vLLM FP8 Engine (available on 80GB GPU)")

            # Enforce ubatch_size <= batch_size automatically
            batch_val = int(self.query_one("#sel-batch", Select).value)
            ubatch_sel = self.query_one("#sel-ubatch", Select)
            if int(ubatch_sel.value) > batch_val:
                ubatch_sel.value = _nearest_option(min(batch_val, 512), UBATCH_OPTIONS)

            use_vllm = bool(sw_vllm.value)
            mtp_on = bool(self.query_one("#sw-mtp", Switch).value)

            # Grey out GGUF-only controls when vLLM FP8 is enabled
            self.query_one("#sel-quant", Select).disabled = use_vllm
            self.query_one("#sel-lazy", Select).disabled = use_vllm
            self.query_one("#sel-kv", Select).disabled = use_vllm
            self.query_one("#sel-batch", Select).disabled = use_vllm
            self.query_one("#sel-ubatch", Select).disabled = use_vllm
            self.query_one("#sw-mtp", Switch).disabled = use_vllm
            self.query_one("#sel-draft-max", Select).disabled = use_vllm or (not mtp_on)
        finally:
            self._suppress_events = False

        # Highlight active preset pill button
        active_id = {
            ("T4", False): "preset-t4",
            ("L4", False): "preset-l4",
            ("A100-40GB", False): "preset-a100-40",
            ("A100-80GB", False): "preset-a100-80",
            ("H100", True): "preset-h100",
        }.get((gpu_target, bool(sw_vllm.value)), "")
        for bid in ("preset-t4", "preset-l4", "preset-a100-40", "preset-a100-80", "preset-h100"):
            self.query_one(f"#{bid}", Button).set_class(bid == active_id, "preset-active")

    def _collect_config(self) -> colab_config.EffectiveColabConfig:
        gpu_target = str(self.query_one("#sel-gpu-target", Select).value)
        gpu, high_mem, _base_profile = GPU_TARGET_META.get(gpu_target, ("L4", False, "pro-l4-24gb"))
        model = str(self.query_one("#sel-model", Select).value)
        profile = _profile_for(gpu_target, model)
        batch_size = int(self.query_one("#sel-batch", Select).value)
        ubatch_size = min(batch_size, int(self.query_one("#sel-ubatch", Select).value))
        use_vllm = (
            model != "fable5"
            and bool(self.query_one("#sw-vllm", Switch).value)
            and colab_config.gpu_supports_vllm_fp8(gpu, high_mem, profile)
        )

        return colab_config.resolve_config(
            cli_overrides={
                "profile": profile,
                "gpu": gpu,
                "high_mem": high_mem,
                "quant": str(self.query_one("#sel-quant", Select).value),
                "ctx_size": int(self.query_one("#sel-ctx", Select).value),
                "parallel": int(self.query_one("#sel-parallel", Select).value),
                "batch_size": batch_size,
                "ubatch_size": ubatch_size,
                "lazy_mode": str(self.query_one("#sel-lazy", Select).value),
                "cache_kv": str(self.query_one("#sel-kv", Select).value),
                "enable_mtp": bool(self.query_one("#sw-mtp", Switch).value),
                "mtp_draft_max": int(self.query_one("#sel-draft-max", Select).value),
                "reasoning_effort": str(self.query_one("#sel-reasoning", Select).value),
                "temp": float(str(self.query_one("#sel-temp", Select).value)),
                "presence_penalty": float(str(self.query_one("#sel-pp", Select).value)),
                "use_vllm": use_vllm,
                "session": self._sanitized_session(),
                "idle_timeout_minutes": int(self.query_one("#sel-idle-timeout", Select).value),
            },
            env_path=self.env_path,
        )

    def _refresh_dashboard(self) -> None:
        self.cfg = self._collect_config()
        est = colab_config.estimate_vram_and_speed(self.cfg)
        pct = min(100.0, max(0.0, (est["estimated_vram_gb"] / max(1.0, est["usable_vram_gb"])) * 100.0))

        has_oom = est["status"] == "OOM_RISK"
        has_ram_warn = bool(est["ram_warning"])
        self._is_launch_safe = not (has_oom or has_ram_warn)

        vram_card = self.query_one("#vram-card", Vertical)
        vram_card.set_class(not has_oom and not has_ram_warn and est["status"] == "SAFE", "safe")
        vram_card.set_class(not has_oom and (est["status"] == "TIGHT" or has_ram_warn), "tight")
        vram_card.set_class(has_oom, "oom")

        badge = {
            "SAFE": "● SAFE",
            "TIGHT": "▲ TIGHT",
            "OOM_RISK": "✖ OOM BLOCKED",
        }[est["status"]]
        self.query_one("#vram-headline", Static).update(
            f"{badge}  ·  {est['estimated_vram_gb']:.2f} / {est['usable_vram_gb']:.1f} GiB  "
            f"({est['headroom_gb']:+.2f} GiB free)"
        )
        self.query_one("#vram-bar", ProgressBar).update(progress=pct)

        if self.cfg.use_vllm:
            engram_txt = "vLLM FP8 (56.0 GB in VRAM)"
        elif self.cfg.engram_in_vram:
            engram_txt = "Engram in 80GB VRAM"
        elif self.cfg.lazy_mode == "off":
            engram_txt = "Engram pinned in Host RAM (load-mode=none)"
        else:
            engram_txt = "Engram streamed from SSD (lazy mmap)"
        self.query_one("#vram-detail", Static).update(f"{est['gpu_label']}  ·  {engram_txt}")

        warn_lines: list[str] = []
        if has_oom:
            warn_lines.append("VRAM OOM RISK — Press [Ctrl+F] Auto-Fix before launching!")
        if has_ram_warn:
            warn_lines.append(f"RAM RISK: {est['ram_warning']} — Press [Ctrl+F] Auto-Fix!")
        self.query_one("#vram-warning", Static).update("\n".join(warn_lines))

        engine_name = "vLLM FP8" if self.cfg.use_vllm else f"llama-server · {self.cfg.quant}"
        mtp_badge = "N/A" if self.cfg.use_vllm else (f"ON ({self.cfg.mtp_draft_max})" if self.cfg.enable_mtp else "OFF")
        ctx_k = self.cfg.ctx_size // 1024
        idle_badge = f"{self.cfg.idle_timeout_minutes}m" if self.cfg.idle_timeout_minutes > 0 else "OFF"
        self.query_one("#speed-headline", Static).update(f"Est. Speed: {est['est_tps_range']}  ·  {ctx_k}K Unified KV")
        self.query_one("#speed-meta", Static).update(
            f"Engine: {engine_name}\n"
            f"MTP: {mtp_badge}  ·  Reasoning: {self.cfg.reasoning_effort.upper()}  ·  Slots: {self.cfg.parallel}  ·  Auto-Stop: {idle_badge}"
        )

        cli_preview = colab_config.build_cli_preview(self.cfg)
        if self._guard_on():
            cli_preview += " --guard"
        self.query_one("#cli-box", Static).update(f"$ {cli_preview}")

        # Hard launch guard: disable Launch button if OOM or RAM hazard detected
        btn_launch = self.query_one("#btn-launch", Button)
        btn_launch.disabled = not self._is_launch_safe
        btn_autofix = self.query_one("#btn-autofix", Button)
        btn_autofix.variant = "error" if not self._is_launch_safe else "warning"

    @on(Button.Pressed, "#preset-t4")
    def _p_t4(self) -> None:
        self._apply_preset("T4")

    @on(Button.Pressed, "#preset-l4")
    def _p_l4(self) -> None:
        self._apply_preset("L4")

    @on(Button.Pressed, "#preset-a100-40")
    def _p_a100_40(self) -> None:
        self._apply_preset("A100-40GB")

    @on(Button.Pressed, "#preset-a100-80")
    def _p_a100_80(self) -> None:
        self._apply_preset("A100-80GB")

    @on(Button.Pressed, "#preset-h100")
    def _p_h100(self) -> None:
        self._apply_preset("H100", use_vllm=True)

    @on(Select.Changed, "#sel-gpu-target")
    def _on_gpu_changed(self, event: Select.Changed) -> None:
        if self._suppress_events or event.value is Select.BLANK:
            return
        new_target = str(event.value)
        if new_target == self._last_gpu_target:
            return
        # Switching GPU automatically applies safe defaults for that GPU tier so users never hit OOM
        self._apply_preset(new_target)

    @on(Select.Changed, "#sel-model")
    def _on_model_changed(self, event: Select.Changed) -> None:
        if self._suppress_events or event.value is Select.BLANK:
            return
        self._apply_preset(str(self.query_one("#sel-gpu-target", Select).value))

    @on(Select.Changed)
    def _on_select_changed(self, event: Select.Changed) -> None:
        if self._suppress_events or event.select.id in ("sel-gpu-target", "sel-model"):
            return
        self._sync_widget_constraints()
        self._refresh_dashboard()

    @on(Switch.Changed)
    def _on_switch_changed(self, _event: Switch.Changed) -> None:
        if self._suppress_events:
            return
        self._sync_widget_constraints()
        self._refresh_dashboard()

    @on(Input.Changed, "#in-session")
    def _on_session_changed(self, _event: Input.Changed) -> None:
        if self._suppress_events:
            return
        self._refresh_dashboard()

    def action_auto_fix(self) -> None:
        fixed, fixes = colab_config.auto_fix_config(self._collect_config())
        if not fixes:
            self._set_banner("✓ Configuration is already safe for the selected GPU.", level="ok")
            self.notify("Config is already optimal & safe!", timeout=3)
            return
        self._apply_cfg_to_widgets(fixed)
        summary = "; ".join(fixes[:3])
        self._set_banner(f"✓ Auto-Fixed: {summary}", level="ok")
        self.notify(f"Auto-Fixed {len(fixes)} setting(s): {summary}", timeout=5)

    def _save_to_env(self, *, require_safe: bool = False, try_live: bool = False) -> bool:
        self._refresh_dashboard()
        if require_safe and not self._is_launch_safe:
            msg = "Launch blocked: VRAM/RAM hazard detected. Press Ctrl+F (Auto-Fix) first!"
            self._set_banner(f"✖ {msg}", level="error")
            self.notify(msg, severity="error", timeout=5)
            return False
        if not self._is_launch_safe:
            # Auto-heal cleanly if user tries to save an unsafe combination!
            fixed, fixes = colab_config.auto_fix_config(self.cfg)
            self._apply_cfg_to_widgets(fixed)
            colab_config.upsert_env_vars(self.env_path, self._env_updates(fixed), source="tui-auto-fix")
            note = f"Auto-repaired unsafe combo & saved safe config ({'; '.join(fixes[:2])})"
            self._set_banner(f"✓ {note}", level="warn")
            self.notify(note, severity="warning", timeout=5)
            return True

        colab_config.upsert_env_vars(self.env_path, self._env_updates(self.cfg), source="tui-save")
        idle_label = f"{self.cfg.idle_timeout_minutes}m" if self.cfg.idle_timeout_minutes > 0 else "OFF"
        if try_live:
            live_res = colab_config.apply_live_config(self.env_path, self.cfg, timeout=2.0)
            if live_res.get("ok"):
                msg = (
                    f"Saved .env & Applied LIVE (zero downtime): "
                    f"idle={idle_label} · reasoning={self.cfg.reasoning_effort}"
                )
                self._set_banner(f"✓ {msg}", level="ok")
                self.notify(msg, timeout=4)
                return True

        msg = f"Saved to {self.env_path} ({self.cfg.profile} · {self.cfg.quant} · {self.cfg.ctx_size // 1024}K · idle={idle_label})"
        self._set_banner(f"✓ {msg}", level="ok")
        self.notify(msg, timeout=3)
        return True

    def action_save_config(self) -> None:
        self._save_to_env(require_safe=False, try_live=True)

    def action_apply_live(self) -> None:
        self._refresh_dashboard()
        colab_config.upsert_env_vars(self.env_path, self._env_updates(self.cfg), source="tui-apply-live")
        live_res = colab_config.apply_live_config(self.env_path, self.cfg, timeout=5.0)
        idle_label = f"{self.cfg.idle_timeout_minutes}m" if self.cfg.idle_timeout_minutes > 0 else "OFF"
        if live_res.get("ok"):
            msg = (
                f"Applied LIVE to running Colab (no restart): "
                f"idle={idle_label} · reasoning={self.cfg.reasoning_effort}"
            )
            self._set_banner(f"⚡ {msg}", level="ok")
            self.notify(msg, timeout=4)
        else:
            reason = live_res.get("reason", "unreachable")
            msg = f"Saved .env · Colab offline (will apply on next launch): {reason}"
            self._set_banner(f"▲ {msg}", level="warn")
            self.notify(msg, severity="warning", timeout=5)

    def action_save_and_launch(self) -> None:
        if self._save_to_env(require_safe=True, try_live=False):
            self._launch_guard = self._guard_on()
            self.exit("launch")

    def action_reconnect_tunnel(self) -> None:
        self.exit("reconnect")

    def action_stop_all(self) -> None:
        self.exit("stop")

    def action_reset_profile(self) -> None:
        gpu_target = str(self.query_one("#sel-gpu-target", Select).value)
        model = str(self.query_one("#sel-model", Select).value)
        profile = _profile_for(gpu_target, model)
        colab_config.reset_env_overrides(self.env_path, profile=profile, source="tui-reset")
        self._apply_preset(gpu_target)
        self._set_banner(f"✓ Reset {self.env_path} overrides to clean '{profile}' defaults.", level="ok")

    def action_quit_app(self) -> None:
        self.exit(None)

    @on(Button.Pressed, "#btn-save")
    def _btn_save(self) -> None:
        self.action_save_config()

    @on(Button.Pressed, "#btn-apply-live")
    def _btn_apply_live(self) -> None:
        self.action_apply_live()

    @on(Button.Pressed, "#btn-launch")
    def _btn_launch(self) -> None:
        self.action_save_and_launch()

    @on(Button.Pressed, "#btn-reconnect")
    def _btn_reconnect(self) -> None:
        self.action_reconnect_tunnel()

    @on(Button.Pressed, "#btn-stop")
    def _btn_stop(self) -> None:
        self.action_stop_all()

    @on(Button.Pressed, "#btn-autofix")
    def _btn_autofix(self) -> None:
        self.action_auto_fix()

    @on(Button.Pressed, "#btn-reset")
    def _btn_reset(self) -> None:
        self.action_reset_profile()

    @on(Button.Pressed, "#btn-quit")
    def _btn_quit(self) -> None:
        self.action_quit_app()


def main() -> int:
    parser = argparse.ArgumentParser(description="Launch Qwen 4 Colab Studio Terminal UI")
    parser.add_argument("--env-file", type=Path, default=colab_config.DEFAULT_ENV_PATH)
    args = parser.parse_args()

    if not sys.stdin.isatty() or not sys.stdout.isatty():
        print("Non-interactive terminal detected — showing effective config table instead of TUI:\n")
        subprocess.run(
            [sys.executable, str(SCRIPT_DIR / "colab_remote.py"), "--env-file", str(args.env_file), "config", "show"],
            check=False,
        )
        return 0

    app = Qwen4ConfigApp(env_path=args.env_file)
    result = app.run()
    if result == "launch":
        print("\n[tui] Config saved & verified safe! Launching Colab Qwen 4 server & Podman worker ...\n")
        launch_cmd = [
            sys.executable,
            str(SCRIPT_DIR / "colab_remote.py"),
            "--env-file",
            str(args.env_file),
            "up",
        ]
        if getattr(app, "_launch_guard", False):
            launch_cmd.append("--guard")
        os.execv(sys.executable, launch_cmd)
    if result == "reconnect":
        print("\n[tui] Reconnecting Cloudflare tunnel (LLM backend untouched) ...\n")
        os.execv(
            sys.executable,
            [sys.executable, str(SCRIPT_DIR / "colab_remote.py"), "--env-file", str(args.env_file), "reconnect"],
        )
    if result == "stop":
        print("\n[tui] Stopping remote Colab GPU VM and local Podman worker ...\n")
        rc1 = subprocess.run(
            [sys.executable, str(SCRIPT_DIR / "colab_remote.py"), "--env-file", str(args.env_file), "down"],
            check=False,
        ).returncode
        rc2 = subprocess.run(
            [str(SCRIPT_DIR / "worker.sh"), "down"],
            check=False,
        ).returncode
        return 0 if (rc1 == 0 or rc2 == 0) else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
