#!/usr/bin/env python3
"""
Keyboard-first Qwen4 Colab Studio TUI (nmtui/lazygit-inspired).

Design goals:
  - No mouse required: j/k, Enter, Esc, s/a/u/d/g/r/f/?, q.
  - Left section list, right detail pane, dynamic footer hints.
  - Modal editors for each section; confirmations for launch/down/quit.
  - Existing `colab_tui.py` remains available via `--classic`.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

from rich.text import Text
from textual import on
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import Footer, Input, Label, ListItem, ListView, Select, Static, Switch

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))

import colab_config  # noqa: E402
import colab_tui  # noqa: E402  (reuse the validated option tables)

GPU_TARGET_OPTIONS = colab_tui.GPU_TARGET_OPTIONS
GPU_TARGET_META = colab_tui.GPU_TARGET_META
CTX_OPTIONS = colab_tui.CTX_OPTIONS
PARALLEL_OPTIONS = colab_tui.PARALLEL_OPTIONS
LAZY_OPTIONS = colab_tui.LAZY_OPTIONS
KV_OPTIONS = colab_tui.KV_OPTIONS
REASONING_OPTIONS = colab_tui.REASONING_OPTIONS
SPEC_MODE_OPTIONS = colab_tui.SPEC_MODE_OPTIONS
MTP_DRAFT_OPTIONS = colab_tui.MTP_DRAFT_OPTIONS
MOE_CACHE_OPTIONS = colab_tui.MOE_CACHE_OPTIONS
BATCH_OPTIONS = colab_tui.BATCH_OPTIONS
UBATCH_OPTIONS = colab_tui.UBATCH_OPTIONS
TEMP_OPTIONS = colab_tui.TEMP_OPTIONS
PENALTY_OPTIONS = colab_tui.PENALTY_OPTIONS
IDLE_TIMEOUT_OPTIONS = colab_tui.IDLE_TIMEOUT_OPTIONS
_nearest_option = colab_tui._nearest_option
_nearest_float_str = colab_tui._nearest_float_str
_cfg_to_gpu_target = colab_tui._cfg_to_gpu_target
_quant_options = colab_tui._quant_options


def _target_for_profile(profile: str) -> str:
    gpu, high_mem = colab_config.PROFILE_DEFAULT_GPU.get(profile, ("L4", False))
    for target, (tgpu, thm, _tp) in GPU_TARGET_META.items():
        if tgpu == gpu and thm == high_mem:
            return target
    return "L4"

SECTIONS: list[tuple[str, str]] = [
    ("model", "Profile & GPU"),
    ("quant", "Quant & Context"),
    ("performance", "Performance"),
    ("sampling", "Sampling"),
    ("lifecycle", "Lifecycle & Guard"),
    ("actions", "Actions"),
]


def _cfg_overrides(cfg: colab_config.EffectiveColabConfig) -> dict[str, Any]:
    return {
        "profile": cfg.profile,
        "gpu": cfg.gpu,
        "high_mem": cfg.high_mem,
        "quant": cfg.quant,
        "ctx_size": cfg.ctx_size,
        "parallel": cfg.parallel,
        "batch_size": cfg.batch_size,
        "ubatch_size": cfg.ubatch_size,
        "lazy_mode": cfg.lazy_mode,
        "cache_kv": cfg.cache_kv,
        "enable_mtp": cfg.enable_mtp,
        "spec_mode": cfg.spec_mode,
        "dflash_file": cfg.dflash_file,
        "mtp_draft_max": cfg.mtp_draft_max,
        "n_cpu_moe": cfg.n_cpu_moe,
        "moe_cache_mib": cfg.moe_cache_mib,
        "moe_cache_cpu_share": cfg.moe_cache_cpu_share,
        "reasoning_effort": cfg.reasoning_effort,
        "temp": cfg.temp,
        "top_p": cfg.top_p,
        "top_k": cfg.top_k,
        "presence_penalty": cfg.presence_penalty,
        "use_vllm": cfg.use_vllm,
        "vision": cfg.vision,
        "mmproj_file": cfg.mmproj_file,
        "mmproj_offload": cfg.mmproj_offload,
        "session": cfg.session,
        "idle_timeout_minutes": cfg.idle_timeout_minutes,
    }


def _source(cfg: colab_config.EffectiveColabConfig, field: str) -> str:
    src = cfg.sources.get(field, "")
    return f"[{src}]" if src else ""


class ConfirmScreen(ModalScreen[bool]):
    BINDINGS = [
        Binding("y", "yes", "Yes", show=True),
        Binding("n", "no", "No", show=True),
        Binding("escape", "no", "Cancel", show=True),
    ]

    def __init__(self, title: str, detail: str) -> None:
        super().__init__()
        self.title = title
        self.detail = detail

    def compose(self) -> ComposeResult:
        with Vertical(id="confirm-box"):
            yield Label(self.title, id="confirm-title")
            yield Static(self.detail, id="confirm-detail")
            yield Static("y = confirm   n / Esc = cancel", id="confirm-hint")

    def action_yes(self) -> None:
        self.dismiss(True)

    def action_no(self) -> None:
        self.dismiss(False)


class HelpScreen(ModalScreen[None]):
    BINDINGS = [
        Binding("escape", "close", "Close", show=True),
        Binding("question_mark", "close", "Close", show=False),
        Binding("q", "close", "Close", show=False),
    ]

    def compose(self) -> ComposeResult:
        text = Text()
        rows = [
            ("j / k", "move between sections"),
            ("Enter", "edit the selected section"),
            ("Esc", "close the editor / go back"),
            ("s", "save .env"),
            ("a", "save + apply live (idle/reasoning)"),
            ("u", "launch Colab (confirmation required)"),
            ("d", "stop Colab VM and worker (confirmation required)"),
            ("g", "toggle Host Guard"),
            ("r", "reconnect Cloudflare tunnel"),
            ("f", "auto-fix unsafe configuration"),
            ("q", "quit"),
            ("?", "this help"),
        ]
        for key, desc in rows:
            text.append(f"{key:<12}", style="bold cyan")
            text.append(f"{desc}\n")
        text.append("\nClassic mouse-heavy UI: qwen4-worker tui --classic\n", style="dim")
        yield Static(text, id="help-text")

    def action_close(self) -> None:
        self.dismiss(None)


class EditorScreen(ModalScreen[dict[str, Any] | None]):
    BINDINGS = [
        Binding("ctrl+s", "submit", "Apply", show=True),
        Binding("f10", "submit", "Apply", show=False),
        Binding("escape", "cancel", "Cancel", show=True),
        Binding("q", "cancel", "Cancel", show=False),
    ]

    FIELD_MAP: dict[str, list[str]] = {
        "model": ["profile", "gpu", "use_vllm", "vision", "mmproj_offload"],
        "quant": ["quant", "ctx_size"],
        "performance": ["parallel", "batch_size", "ubatch_size", "lazy_mode", "cache_kv", "spec_mode", "mtp_draft_max", "moe_cache_mib"],
        "sampling": ["reasoning_effort", "temp", "presence_penalty"],
        "lifecycle": ["session", "idle_timeout_minutes", "guard_enabled"],
    }

    def __init__(self, section: str, cfg: colab_config.EffectiveColabConfig, guard_enabled: bool) -> None:
        super().__init__()
        self.section = section
        self.cfg = cfg
        self.guard_enabled = guard_enabled

    def _label(self, text: str) -> Label:
        return Label(text, classes="editor-label")

    def compose(self) -> ComposeResult:
        titles = {key: label for key, label in SECTIONS}
        profiles = list(colab_config.load_profiles()["profiles"].keys())
        with Vertical(id="editor-box"):
            yield Label(f"Edit · {titles.get(self.section, self.section)}", id="editor-title")
            with Vertical(id="editor-fields"):
                if self.section == "model":
                    yield self._label("Profile")
                    yield Select([(p, p) for p in profiles], value=self.cfg.profile, id="ed-profile", allow_blank=False)
                    yield self._label("GPU target")
                    yield Select(GPU_TARGET_OPTIONS, value=_cfg_to_gpu_target(self.cfg), id="ed-gpu", allow_blank=False)
                    with Horizontal(classes="switch-row"):
                        yield Label("Use vLLM FP8 (80GB base model only)")
                        yield Switch(value=self.cfg.use_vllm, id="ed-use_vllm")
                    with Horizontal(classes="switch-row"):
                        yield Label("Vision projector (mmproj-F16 for screenshots)")
                        yield Switch(value=self.cfg.vision, id="ed-vision")
                    with Horizontal(classes="switch-row"):
                        yield Label("Offload vision mmproj to GPU (OFF = CPU / 0 VRAM on L4)")
                        yield Switch(value=self.cfg.mmproj_offload, id="ed-mmproj_offload")
                elif self.section == "quant":
                    yield self._label("GGUF quantization")
                    yield Select(_quant_options(), value=_nearest_option(self.cfg.quant, _quant_options()), id="ed-quant", allow_blank=False)
                    yield self._label("Unified context window")
                    yield Select(CTX_OPTIONS, value=_nearest_option(self.cfg.ctx_size, CTX_OPTIONS), id="ed-ctx_size", allow_blank=False)
                elif self.section == "performance":
                    yield self._label("Parallel slots")
                    yield Select(PARALLEL_OPTIONS, value=_nearest_option(self.cfg.parallel, PARALLEL_OPTIONS), id="ed-parallel", allow_blank=False)
                    yield self._label("Batch size")
                    yield Select(BATCH_OPTIONS, value=_nearest_option(self.cfg.batch_size, BATCH_OPTIONS), id="ed-batch_size", allow_blank=False)
                    yield self._label("uBatch size (<= batch)")
                    yield Select(UBATCH_OPTIONS, value=_nearest_option(self.cfg.ubatch_size, UBATCH_OPTIONS), id="ed-ubatch_size", allow_blank=False)
                    yield self._label("Engram lazy mode")
                    yield Select(LAZY_OPTIONS, value=_nearest_option(self.cfg.lazy_mode, LAZY_OPTIONS), id="ed-lazy_mode", allow_blank=False)
                    yield self._label("KV cache quantization")
                    yield Select(KV_OPTIONS, value=_nearest_option(self.cfg.cache_kv, KV_OPTIONS), id="ed-cache_kv", allow_blank=False)
                    yield self._label("Speculative decoding mode")
                    yield Select(SPEC_MODE_OPTIONS, value=_nearest_option(self.cfg.spec_mode, SPEC_MODE_OPTIONS), id="ed-spec_mode", allow_blank=False)
                    yield self._label("Draft tokens per step (7 for DFlash2, 3 for MTP)")
                    yield Select(MTP_DRAFT_OPTIONS, value=_nearest_option(self.cfg.mtp_draft_max, MTP_DRAFT_OPTIONS), id="ed-mtp_draft_max", allow_blank=False)
                    yield self._label("MoE GPU hot-expert cache (for CPU-offloaded T4/L4)")
                    yield Select(MOE_CACHE_OPTIONS, value=_nearest_option(self.cfg.moe_cache_mib, MOE_CACHE_OPTIONS), id="ed-moe_cache_mib", allow_blank=False)
                elif self.section == "sampling":
                    yield self._label("Reasoning effort")
                    yield Select(REASONING_OPTIONS, value=_nearest_option(self.cfg.reasoning_effort, REASONING_OPTIONS), id="ed-reasoning_effort", allow_blank=False)
                    yield self._label("Temperature")
                    yield Select(TEMP_OPTIONS, value=_nearest_float_str(self.cfg.temp, TEMP_OPTIONS), id="ed-temp", allow_blank=False)
                    yield self._label("Presence penalty")
                    yield Select(PENALTY_OPTIONS, value=_nearest_float_str(self.cfg.presence_penalty, PENALTY_OPTIONS), id="ed-presence_penalty", allow_blank=False)
                elif self.section == "lifecycle":
                    yield self._label("Colab session name")
                    yield Input(value=self.cfg.session, restrict=r"[A-Za-z0-9_-]*", max_length=40, id="ed-session")
                    yield self._label("Idle auto-shutdown")
                    yield Select(IDLE_TIMEOUT_OPTIONS, value=_nearest_option(self.cfg.idle_timeout_minutes, IDLE_TIMEOUT_OPTIONS), id="ed-idle_timeout_minutes", allow_blank=False)
                    with Horizontal(classes="switch-row"):
                        yield Label("Host Guard (keepalive + real idle stop)")
                        yield Switch(value=self.guard_enabled, id="ed-guard_enabled")
            yield Static("Ctrl+S / F10 = apply   ·   Esc = cancel", id="editor-hint")

    def on_mount(self) -> None:
        widgets = list(self.query("#editor-fields Select, #editor-fields Input"))
        if widgets:
            widgets[0].focus()

    @on(Select.Changed, "#ed-profile")
    def _on_profile_changed(self, event: Select.Changed) -> None:
        if event.value is Select.BLANK or self.section != "model":
            return
        target = _target_for_profile(str(event.value))
        gpu_sel = self.query_one("#ed-gpu", Select)
        gpu_sel.value = target

    def action_submit(self) -> None:
        fields = self.FIELD_MAP.get(self.section, [])
        values: dict[str, Any] = {}
        for field in fields:
            widget = self.query_one(f"#ed-{field}")
            values[field] = widget.value
        if "session" in values:
            clean = re.sub(r"[^A-Za-z0-9_-]+", "-", str(values["session"]).strip()).strip("-")
            values["session"] = clean or "qwen4-worker"
        if self.section == "model":
            target = str(values.pop("gpu"))
            gpu, high_mem, _profile = GPU_TARGET_META.get(target, ("L4", False, "pro-l4-24gb"))
            values["gpu"] = gpu
            values["high_mem"] = high_mem
        self.dismiss(values)

    def action_cancel(self) -> None:
        self.dismiss(None)


class QwenTuiApp(App[str | None]):
    TITLE = "QWEN4 COLAB STUDIO"
    SUB_TITLE = "Keyboard-first configuration"

    CSS = """
    Screen { background: $surface; }
    #status { dock: top; height: 1; background: $boost; color: $text; padding: 0 1; }
    #main { height: 1fr; }
    #sections { width: 24; border: round $primary; background: $panel; }
    #sections > ListItem { padding: 0 1; }
    #sections > ListItem.-highlight { background: $primary 30%; }
    #detail { height: 1fr; border: round $accent; padding: 1 2; background: $panel; }
    #hint { height: 1; color: $text-muted; padding: 0 1; }
    Footer { background: $boost; }
    .switch-row { height: auto; margin-top: 1; }
    .switch-row > Label { width: 1fr; }
    ModalScreen { align: center middle; }
    #editor-box, #confirm-box { width: 76; height: auto; max-height: 90%; border: round $accent; padding: 1 2; background: $panel; }
    #editor-title, #confirm-title { text-style: bold; color: $accent; margin-bottom: 1; }
    .editor-label { margin-top: 1; color: $text-muted; }
    #editor-hint, #confirm-hint { margin-top: 1; color: $text-muted; }
    #confirm-detail { margin-top: 1; }
    #help-text { width: 70; height: auto; border: round $accent; padding: 1 2; background: $panel; }
    """

    BINDINGS = [
        Binding("j", "move_down", "Down", show=True),
        Binding("k", "move_up", "Up", show=True),
        Binding("enter", "edit_section", "Edit", show=True),
        Binding("s", "save", "Save", show=True),
        Binding("a", "apply_live", "Apply", show=True),
        Binding("u", "launch", "Launch", show=True),
        Binding("d", "down_vm", "Down VM", show=True),
        Binding("g", "toggle_guard", "Guard", show=True),
        Binding("r", "reconnect", "Reconnect", show=True),
        Binding("f", "auto_fix", "Auto-fix", show=True),
        Binding("question_mark", "help", "Help", show=True),
        Binding("q", "quit_app", "Quit", show=True),
    ]

    def __init__(self, env_path: Path = colab_config.DEFAULT_ENV_PATH) -> None:
        super().__init__()
        self.env_path = env_path
        self.cfg, self._startup_warning = colab_config.resolve_config_safe(env_path=env_path)
        env = colab_config.load_env_file(env_path)
        raw = str(env.get("COLAB_GUARD_ENABLED", "1")).strip().lower()
        self.guard_enabled = raw not in ("0", "false", "no", "off")
        self.launch_guard = self.guard_enabled
        self.dirty = False
        self._section_index = 0

    def compose(self) -> ComposeResult:
        yield Static("", id="status")
        with Horizontal(id="main"):
            yield ListView(
                *[ListItem(Label(label), id=f"sec-{key}") for key, label in SECTIONS],
                id="sections",
            )
            yield Static("", id="detail")
        yield Static(
            "j/k move · Enter edit · s save · a apply · u launch · d down · g guard · ? help · q quit",
            id="hint",
        )
        yield Footer()

    def on_mount(self) -> None:
        sections = self.query_one("#sections", ListView)
        sections.index = 0
        sections.focus()
        self._refresh()
        if self._startup_warning:
            self.notify(self._startup_warning, severity="warning", timeout=6)

    @on(ListView.Highlighted, "#sections")
    def _on_section_highlighted(self, event: ListView.Highlighted) -> None:
        if event.item is not None:
            self._section_index = max(0, self.query_one("#sections", ListView).index or 0)
            self._refresh_detail()

    @on(ListView.Selected, "#sections")
    def _on_section_selected(self, _event: ListView.Selected) -> None:
        self.action_edit_section()

    def _section_key(self) -> str:
        return SECTIONS[min(self._section_index, len(SECTIONS) - 1)][0]

    def action_move_down(self) -> None:
        self._section_index = min(len(SECTIONS) - 1, self._section_index + 1)
        self.query_one("#sections", ListView).index = self._section_index
        self.query_one("#sections", ListView).focus()
        self._refresh_detail()

    def action_move_up(self) -> None:
        self._section_index = max(0, self._section_index - 1)
        self.query_one("#sections", ListView).index = self._section_index
        self.query_one("#sections", ListView).focus()
        self._refresh_detail()

    def action_edit_section(self) -> None:
        section = self._section_key()
        if section == "actions":
            self.notify("Use u (launch), d (down), r (reconnect), s (save), a (apply) or f (auto-fix).", timeout=4)
            return
        self.push_screen(EditorScreen(section, self.cfg, self.guard_enabled), self._on_editor_result)

    def _on_editor_result(self, changes: dict[str, Any] | None) -> None:
        if not changes:
            return
        self._apply_changes(changes)

    def _apply_changes(self, changes: dict[str, Any]) -> None:
        changes = dict(changes)
        if "guard_enabled" in changes:
            self.guard_enabled = bool(changes.pop("guard_enabled"))
        profile_changed = "profile" in changes and changes["profile"] != self.cfg.profile
        try:
            if profile_changed:
                base = colab_config.resolve_config(
                    cli_overrides={"profile": changes["profile"]}, env_dict={}
                )
                overrides = _cfg_overrides(base)
            else:
                overrides = _cfg_overrides(self.cfg)
            overrides.update({k: v for k, v in changes.items() if k != "profile"})
            if profile_changed:
                overrides["profile"] = changes["profile"]
            new_cfg = colab_config.resolve_config(cli_overrides=overrides, env_dict={})
            new_cfg, fixes = colab_config.auto_fix_config(new_cfg)
        except ValueError as exc:
            self.notify(f"Cannot apply: {exc}", severity="error", timeout=6)
            return
        self.cfg = new_cfg
        self.dirty = True
        if fixes:
            self.notify("Auto-fixed: " + "; ".join(fixes[:3]), severity="warning", timeout=6)
        self._refresh()

    def _source_text(self, field: str) -> str:
        return f" {_source(self.cfg, field)}" if _source(self.cfg, field) else ""

    def _render_detail(self) -> Text:
        t = Text()
        section = self._section_key()
        cfg = self.cfg
        est = colab_config.estimate_vram_and_speed(cfg)

        def row(label: str, value: str, field: str = "") -> None:
            t.append(f"{label:<20}", style="bold")
            t.append(f"{value}{self._source_text(field)}\n")

        if section == "model":
            row("Profile", cfg.profile, "profile")
            row("GPU", f"{cfg.gpu}{' high-mem' if cfg.high_mem else ''}", "gpu")
            row("Engine", "vLLM FP8" if cfg.use_vllm else "llama-server", "use_vllm")
            row(
                "Vision (mmproj)",
                f"ON ({cfg.mmproj_file}, {'GPU' if cfg.mmproj_offload else 'CPU / 0 VRAM'})" if cfg.vision else "OFF (text-only)",
                "vision",
            )
            row("Served model", "from COLAB_SERVED_MODEL")
        elif section == "quant":
            row("Quantization", cfg.quant, "quant")
            row("Context", f"{cfg.ctx_size // 1024}K unified", "ctx_size")
            row("KV cache", cfg.cache_kv, "cache_kv")
        elif section == "performance":
            row("Parallel slots", str(cfg.parallel), "parallel")
            row("Batch / uBatch", f"{cfg.batch_size} / {cfg.ubatch_size}", "batch_size")
            row("Lazy mode", cfg.lazy_mode, "lazy_mode")
            row(
                "Speculative",
                f"{cfg.spec_mode.upper()} (draft={cfg.mtp_draft_max})" if (cfg.enable_mtp and cfg.spec_mode != "off") else "OFF",
                "spec_mode",
            )
            row(
                "MoE expert cache",
                f"{cfg.moe_cache_mib} MiB (n_cpu_moe={cfg.n_cpu_moe})" if (cfg.moe_cache_mib > 0 or cfg.n_cpu_moe > 0) else "OFF (100% GPU)",
                "moe_cache_mib",
            )
        elif section == "sampling":
            row("Reasoning", cfg.reasoning_effort, "reasoning_effort")
            row("Temperature", str(cfg.temp), "temp")
            row("Presence penalty", str(cfg.presence_penalty), "presence_penalty")
        elif section == "lifecycle":
            row("Session", cfg.session, "session")
            row("Idle timeout", f"{cfg.idle_timeout_minutes} min" if cfg.idle_timeout_minutes else "disabled", "idle_timeout_minutes")
            row("Host Guard", "ON" if self.guard_enabled else "OFF")
        else:
            t.append("Actions\n\n", style="bold")
            t.append("u  Launch Colab Qwen 4 (with Guard if enabled)\n")
            t.append("d  Stop Colab VM and local worker\n")
            t.append("r  Reconnect Cloudflare tunnel\n")
            t.append("a  Save + apply live (idle/reasoning)\n")
            t.append("s  Save .env\n")
            t.append("f  Auto-fix unsafe configuration\n")
            t.append("\nAll actions are keyboard-only; mouse is optional.\n")

        t.append("\n")
        t.append(f"VRAM: {est['estimated_vram_gb']:.2f} / {est['usable_vram_gb']:.1f} GiB", style="bold")
        t.append(f"  ({est['headroom_gb']:+.2f} GiB)  ", style="dim")
        status_style = {"SAFE": "green", "TIGHT": "yellow", "OOM_RISK": "red"}.get(est["status"], "white")
        t.append(est["status"], style=f"bold {status_style}")
        if est["ram_warning"]:
            t.append(f"\nRAM: {est['ram_warning']}", style="red")
        if self.dirty:
            t.append("\n\n● Unsaved changes — press s to save", style="yellow")
        return t

    def _refresh_detail(self) -> None:
        self.query_one("#detail", Static).update(self._render_detail())

    def _refresh(self) -> None:
        cfg = self.cfg
        status = Text()
        status.append("Qwen4 ", style="bold cyan")
        status.append(f"{cfg.profile} · {cfg.gpu}{' HM' if cfg.high_mem else ''} · ")
        status.append(f"{cfg.quant} · {cfg.ctx_size // 1024}K · {cfg.parallel} slots · ")
        if cfg.vision:
            status.append("Vision ON · ", style="cyan")
        status.append("Guard " + ("ON" if self.guard_enabled else "OFF"), style="green" if self.guard_enabled else "yellow")
        if self.dirty:
            status.append(" · UNSAVED", style="yellow")
        self.query_one("#status", Static).update(status)
        self._refresh_detail()

    def _save_to_env(self) -> bool:
        try:
            updates = self.cfg.to_env_overrides()
            updates["COLAB_GUARD_ENABLED"] = "1" if self.guard_enabled else "0"
            colab_config.upsert_env_vars(self.env_path, updates, source="tui-save")
        except OSError as exc:
            self.notify(f"Save failed: {exc}", severity="error", timeout=6)
            return False
        self.dirty = False
        self._refresh()
        self.notify(f"Saved {self.env_path}", timeout=3)
        return True

    def action_save(self) -> None:
        self._save_to_env()

    def action_apply_live(self) -> None:
        if not self._save_to_env():
            return
        res = colab_config.apply_live_config(self.env_path, self.cfg)
        if res.get("ok"):
            self.notify("Saved and applied live to the running Colab proxy.", timeout=4)
        else:
            self.notify(f"Saved; live apply failed: {res.get('reason', 'offline')}", severity="warning", timeout=6)

    def action_auto_fix(self) -> None:
        fixed, fixes = colab_config.auto_fix_config(self.cfg)
        self.cfg = fixed
        self.dirty = True
        self._refresh()
        self.notify("; ".join(fixes[:3]) if fixes else "Configuration is already safe.", timeout=4)

    def action_toggle_guard(self) -> None:
        self.guard_enabled = not self.guard_enabled
        self.dirty = True
        self._save_to_env()
        self.notify(f"Host Guard {'ON' if self.guard_enabled else 'OFF'}", timeout=3)

    def action_launch(self) -> None:
        if self.dirty and not self._save_to_env():
            return
        detail = (
            f"Profile: {self.cfg.profile}\n"
            f"GPU: {self.cfg.gpu}{' high-mem' if self.cfg.high_mem else ''}\n"
            f"Quant: {self.cfg.quant}\n"
            f"Context: {self.cfg.ctx_size // 1024}K · {self.cfg.parallel} slots\n"
            f"Host Guard: {'ON' if self.guard_enabled else 'OFF'}\n\n"
            "Provision/reuse the Colab VM and restart the Podman worker?"
        )
        self.push_screen(ConfirmScreen("Launch Colab Qwen 4?", detail), self._on_launch_confirm)

    def _on_launch_confirm(self, confirmed: bool | None) -> None:
        if confirmed:
            self.launch_guard = self.guard_enabled
            self.exit("launch")

    def action_down_vm(self) -> None:
        self.push_screen(
            ConfirmScreen(
                "Stop Colab VM?",
                "This stops the remote GPU and the Host Guard.\nThe local Podman worker will also be stopped.",
            ),
            self._on_down_confirm,
        )

    def _on_down_confirm(self, confirmed: bool | None) -> None:
        if confirmed:
            self.exit("stop")

    def action_reconnect(self) -> None:
        if self.dirty and not self._save_to_env():
            return
        self.exit("reconnect")

    def action_help(self) -> None:
        self.push_screen(HelpScreen())

    def action_quit_app(self) -> None:
        if self.dirty:
            self.push_screen(
                ConfirmScreen("Unsaved changes", "Discard unsaved configuration changes and quit?"),
                self._on_quit_confirm,
            )
            return
        self.exit(None)

    def _on_quit_confirm(self, confirmed: bool | None) -> None:
        if confirmed:
            self.exit(None)


def main() -> int:
    parser = argparse.ArgumentParser(description="Keyboard-first Qwen4 Colab Studio TUI")
    parser.add_argument("--env-file", type=Path, default=colab_config.DEFAULT_ENV_PATH)
    parser.add_argument("--classic", action="store_true", help="Open the legacy mouse-heavy TUI")
    args = parser.parse_args()

    if args.classic:
        os.execv(
            sys.executable,
            [sys.executable, str(SCRIPT_DIR / "colab_tui.py"), "--env-file", str(args.env_file)],
        )

    if not sys.stdin.isatty() or not sys.stdout.isatty():
        print("Non-interactive terminal detected — showing effective config table instead of TUI:\n")
        subprocess.run(
            [sys.executable, str(SCRIPT_DIR / "colab_remote.py"), "--env-file", str(args.env_file), "config", "show"],
            check=False,
        )
        return 0

    app = QwenTuiApp(env_path=args.env_file)
    result = app.run()
    if result == "launch":
        cmd = [
            sys.executable,
            str(SCRIPT_DIR / "colab_remote.py"),
            "--env-file",
            str(args.env_file),
            "up",
        ]
        if getattr(app, "launch_guard", False):
            cmd.append("--guard")
        os.execv(sys.executable, cmd)
    if result == "reconnect":
        os.execv(
            sys.executable,
            [sys.executable, str(SCRIPT_DIR / "colab_remote.py"), "--env-file", str(args.env_file), "reconnect"],
        )
    if result == "stop":
        rc1 = subprocess.run(
            [sys.executable, str(SCRIPT_DIR / "colab_remote.py"), "--env-file", str(args.env_file), "down"],
            check=False,
        ).returncode
        rc2 = subprocess.run([str(SCRIPT_DIR / "worker.sh"), "down"], check=False).returncode
        return 0 if (rc1 == 0 or rc2 == 0) else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
