#!/usr/bin/env python3
"""
Interactive Terminal UI (Textual) for Configuring Local-to-Colab Qwen 4.

Launch via:
  - `qwen4-worker config`
  - `qwen4-worker tui`
  - `make colab-tui`
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from textual import on
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Container, Horizontal, ScrollableContainer, Vertical
from textual.widgets import Button, Footer, Header, Input, Label, ProgressBar, Select, Static, Switch

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))

import colab_config  # noqa: E402

CTX_OPTIONS = [
    ("32K (32,768)", 32768),
    ("64K (65,536)", 65536),
    ("96K (98,304)", 98304),
    ("128K (131,072)", 131072),
    ("192K (196,608)", 196608),
    ("256K (262,144)", 262144),
]

PARALLEL_OPTIONS = [
    ("1 slot (max context per task)", 1),
    ("2 slots (2 parallel workers)", 2),
    ("4 slots (A100/H100 batch)", 4),
]

LAZY_OPTIONS = [
    ("off — Pin Engram in Host RAM (L4/A100 fast)", "off"),
    ("on  — Stream Engram from SSD (Free T4 12GB RAM)", "on"),
    ("auto — Lazy only for >4GB tensors", "auto"),
]

KV_OPTIONS = [
    ("q8_0 (recommended quality/VRAM)", "q8_0"),
    ("q4_0 (lowest KV VRAM)", "q4_0"),
    ("f16  (full precision KV)", "f16"),
]

REASONING_OPTIONS = [
    ("low   — Fast Supervisor->Worker default (2-3x faster)", "low"),
    ("high  — Deep reasoning for hard architecture/debug", "high"),
    ("xhigh — Maximum thinking depth", "xhigh"),
    ("off   — Disable thinking completely", "off"),
    ("auto  — Model default", "auto"),
]

MTP_DRAFT_OPTIONS = [
    ("2 tokens", 2),
    ("3 tokens (recommended)", 3),
    ("4 tokens", 4),
]


def _profile_options() -> list[tuple[str, str]]:
    profiles = colab_config.load_profiles()["profiles"]
    labels = {
        "free-t4-16gb": "free-t4-16gb — Free T4 16GB (UD-IQ2_XXS)",
        "pro-l4-24gb": "pro-l4-24gb — Pro L4 24GB (UD-IQ4_XS)",
        "pro-a100-40gb": "pro-a100-40gb — Pro A100 40GB (UD-Q6_K_XL)",
        "ultra-a100-80gb": "ultra-a100-80gb — A100/H100 80GB (UD-Q8_K_XL / vLLM)",
    }
    return [(labels.get(k, k), k) for k in profiles.keys()]


def _quant_options() -> list[tuple[str, str]]:
    return [
        (f"{name} ({info['weights_gb']:.2f} GB — {info['tier_hint']})", name)
        for name, info in colab_config.QUANT_CATALOG.items()
    ]


def _gpu_options() -> list[tuple[str, str]]:
    return [(f"{g} — {colab_config.GPU_SPECS[g]['label']}", g) for g in colab_config.ALLOWED_GPUS]


class Qwen4ConfigApp(App[str | None]):
    """Interactive Colab Qwen 4 Configuration TUI."""

    TITLE = "Local-to-Colab Qwen 4 Configurator"
    SUB_TITLE = "Edit .env defaults, preview VRAM & speed, or launch Colab"

    CSS = """
    Screen {
        background: $surface;
    }
    #root-scroll {
        height: 1fr;
        padding: 1 2;
    }
    #main-columns {
        height: auto;
        width: 100%;
    }
    .pane {
        width: 1fr;
        height: auto;
        border: round $primary;
        padding: 1 2;
        margin: 0 1 1 0;
        background: $panel;
    }
    .section-title {
        text-style: bold;
        color: $accent;
        margin-bottom: 1;
    }
    .field-label {
        margin-top: 1;
        color: $text-muted;
    }
    .inline-row {
        height: auto;
        width: 100%;
        align-vertical: middle;
        margin-top: 1;
    }
    .inline-row > Label {
        width: 1fr;
    }
    .small-input-row {
        height: auto;
        width: 100%;
        margin-top: 1;
    }
    .small-input-col {
        width: 1fr;
        height: auto;
        margin-right: 1;
    }
    #telemetry-box {
        border: round $success;
        padding: 1 2;
        margin-top: 1;
        height: auto;
        background: $surface-darken-1;
    }
    #telemetry-box.tight {
        border: round $warning;
    }
    #telemetry-box.oom {
        border: round $error;
    }
    #vram-bar {
        margin: 1 0;
    }
    #cli-preview {
        color: $text-muted;
        margin-top: 1;
    }
    #status-line {
        height: auto;
        margin: 0 1 1 0;
        color: $success;
        text-style: bold;
    }
    #status-line.error {
        color: $error;
    }
    #actions-bar {
        height: auto;
        width: 100%;
        margin-top: 1;
        align-horizontal: center;
    }
    #actions-bar > Button {
        margin: 0 1;
    }
    """

    BINDINGS = [
        Binding("ctrl+s", "save_config", "Save .env", show=True),
        Binding("ctrl+u", "save_and_launch", "Save & Launch Colab", show=True),
        Binding("ctrl+r", "reset_profile", "Reset to Profile", show=True),
        Binding("q", "quit_app", "Quit", show=True),
    ]

    def __init__(self, env_path: Path = colab_config.DEFAULT_ENV_PATH) -> None:
        super().__init__()
        self.env_path = env_path
        self._suppress_events = False
        self.cfg = colab_config.resolve_config(env_path=self.env_path)

    def compose(self) -> ComposeResult:
        yield Header(show_clock=False)
        with ScrollableContainer(id="root-scroll"):
            with Horizontal(id="main-columns"):
                with Vertical(classes="pane", id="left-pane"):
                    yield Static("1. Hardware & Quantization", classes="section-title")
                    yield Label("Colab Profile Preset", classes="field-label")
                    yield Select(_profile_options(), value=self.cfg.profile, id="sel-profile", allow_blank=False)

                    yield Label("Colab GPU Accelerator", classes="field-label")
                    yield Select(_gpu_options(), value=self.cfg.gpu, id="sel-gpu", allow_blank=False)

                    with Horizontal(classes="inline-row"):
                        yield Label("High-RAM Machine Shape (--high-mem)")
                        yield Switch(value=self.cfg.high_mem, id="sw-high-mem")

                    yield Label("Unsloth Qwen 4 Quantization", classes="field-label")
                    yield Select(_quant_options(), value=self.cfg.quant, id="sel-quant", allow_blank=False)

                    yield Label("Context Window (ctx_size)", classes="field-label")
                    ctx_val = self.cfg.ctx_size if any(v == self.cfg.ctx_size for _, v in CTX_OPTIONS) else 65536
                    yield Select(CTX_OPTIONS, value=ctx_val, id="sel-ctx", allow_blank=False)

                    yield Label("Parallel Worker Slots", classes="field-label")
                    par_val = self.cfg.parallel if any(v == self.cfg.parallel for _, v in PARALLEL_OPTIONS) else 2
                    yield Select(PARALLEL_OPTIONS, value=par_val, id="sel-parallel", allow_blank=False)

                    yield Label("Engram Table Loading (lazy_mode)", classes="field-label")
                    yield Select(LAZY_OPTIONS, value=self.cfg.lazy_mode, id="sel-lazy", allow_blank=False)

                    yield Label("KV Cache Quantization", classes="field-label")
                    yield Select(KV_OPTIONS, value=self.cfg.cache_kv, id="sel-kv", allow_blank=False)

                with Vertical(classes="pane", id="right-pane"):
                    yield Static("2. Speed, Reasoning & Sampling", classes="section-title")

                    with Horizontal(classes="inline-row"):
                        yield Label("Built-in MTP Speculative Decoding (~1.5x tok/s)")
                        yield Switch(value=self.cfg.enable_mtp, id="sw-mtp")

                    yield Label("MTP Draft Tokens per Step", classes="field-label")
                    draft_val = self.cfg.mtp_draft_max if self.cfg.mtp_draft_max in (2, 3, 4) else 3
                    yield Select(MTP_DRAFT_OPTIONS, value=draft_val, id="sel-draft-max", allow_blank=False)

                    yield Label("Qwen 4 Worker Reasoning Effort", classes="field-label")
                    yield Select(REASONING_OPTIONS, value=self.cfg.reasoning_effort, id="sel-reasoning", allow_blank=False)

                    with Horizontal(classes="inline-row"):
                        yield Label("Use vLLM FP8 Engine (A100 80GB / H100 only)")
                        yield Switch(value=self.cfg.use_vllm, id="sw-vllm")

                    with Horizontal(classes="small-input-row"):
                        with Vertical(classes="small-input-col"):
                            yield Label("Batch Size", classes="field-label")
                            yield Input(value=str(self.cfg.batch_size), id="in-batch")
                        with Vertical(classes="small-input-col"):
                            yield Label("uBatch Size", classes="field-label")
                            yield Input(value=str(self.cfg.ubatch_size), id="in-ubatch")

                    with Horizontal(classes="small-input-row"):
                        with Vertical(classes="small-input-col"):
                            yield Label("Temperature", classes="field-label")
                            yield Input(value=str(self.cfg.temp), id="in-temp")
                        with Vertical(classes="small-input-col"):
                            yield Label("Presence Penalty", classes="field-label")
                            yield Input(value=str(self.cfg.presence_penalty), id="in-pp")

                    yield Label("Colab Session Name", classes="field-label")
                    yield Input(value=self.cfg.session, id="in-session")

                    with Container(id="telemetry-box"):
                        yield Static("Live VRAM Budget & Speed Estimate", classes="section-title")
                        yield Static("", id="vram-summary")
                        yield ProgressBar(total=100, show_eta=False, id="vram-bar")
                        yield Static("", id="speed-summary")
                        yield Static("", id="cli-preview")

            yield Static(f"Editing: {self.env_path}", id="status-line")
            with Horizontal(id="actions-bar"):
                yield Button("Save (.env) [Ctrl+S]", variant="primary", id="btn-save")
                yield Button("Save & Launch Colab [Ctrl+U]", variant="success", id="btn-launch")
                yield Button("Reset Profile [Ctrl+R]", variant="warning", id="btn-reset")
                yield Button("Quit [Q]", variant="default", id="btn-quit")
        yield Footer()

    def on_mount(self) -> None:
        self._refresh_telemetry()

    def _apply_profile_defaults_to_widgets(self, profile_name: str) -> None:
        fresh = colab_config.resolve_config(
            cli_overrides={"profile": profile_name},
            env_dict={"COLAB_PROFILE": profile_name},
        )
        self._suppress_events = True
        try:
            self.query_one("#sel-gpu", Select).value = fresh.gpu
            self.query_one("#sw-high-mem", Switch).value = fresh.high_mem
            self.query_one("#sel-quant", Select).value = fresh.quant
            if any(v == fresh.ctx_size for _, v in CTX_OPTIONS):
                self.query_one("#sel-ctx", Select).value = fresh.ctx_size
            if any(v == fresh.parallel for _, v in PARALLEL_OPTIONS):
                self.query_one("#sel-parallel", Select).value = fresh.parallel
            self.query_one("#sel-lazy", Select).value = fresh.lazy_mode
            self.query_one("#sel-kv", Select).value = fresh.cache_kv
            self.query_one("#sw-mtp", Switch).value = fresh.enable_mtp
            self.query_one("#sel-draft-max", Select).value = fresh.mtp_draft_max
            self.query_one("#sel-reasoning", Select).value = fresh.reasoning_effort
            self.query_one("#sw-vllm", Switch).value = fresh.use_vllm
            self.query_one("#in-batch", Input).value = str(fresh.batch_size)
            self.query_one("#in-ubatch", Input).value = str(fresh.ubatch_size)
            self.query_one("#in-temp", Input).value = str(fresh.temp)
            self.query_one("#in-pp", Input).value = str(fresh.presence_penalty)
            self.cfg = fresh
        finally:
            self._suppress_events = False
        self._refresh_telemetry()

    def _collect_config_from_widgets(self) -> tuple[colab_config.EffectiveColabConfig | None, str]:
        try:
            profile = str(self.query_one("#sel-profile", Select).value)
            gpu = str(self.query_one("#sel-gpu", Select).value)
            high_mem = bool(self.query_one("#sw-high-mem", Switch).value)
            quant = str(self.query_one("#sel-quant", Select).value)
            ctx_size = int(self.query_one("#sel-ctx", Select).value)
            parallel = int(self.query_one("#sel-parallel", Select).value)
            lazy_mode = str(self.query_one("#sel-lazy", Select).value)
            cache_kv = str(self.query_one("#sel-kv", Select).value)
            enable_mtp = bool(self.query_one("#sw-mtp", Switch).value)
            mtp_draft_max = int(self.query_one("#sel-draft-max", Select).value)
            reasoning_effort = str(self.query_one("#sel-reasoning", Select).value)
            use_vllm = bool(self.query_one("#sw-vllm", Switch).value)
            batch_size = int(self.query_one("#in-batch", Input).value.strip())
            ubatch_size = int(self.query_one("#in-ubatch", Input).value.strip())
            temp = float(self.query_one("#in-temp", Input).value.strip())
            presence_penalty = float(self.query_one("#in-pp", Input).value.strip())
            session = self.query_one("#in-session", Input).value.strip() or "qwen4-worker"

            eff = colab_config.resolve_config(
                cli_overrides={
                    "profile": profile,
                    "gpu": gpu,
                    "high_mem": high_mem,
                    "quant": quant,
                    "ctx_size": ctx_size,
                    "parallel": parallel,
                    "batch_size": batch_size,
                    "ubatch_size": ubatch_size,
                    "lazy_mode": lazy_mode,
                    "cache_kv": cache_kv,
                    "enable_mtp": enable_mtp,
                    "mtp_draft_max": mtp_draft_max,
                    "reasoning_effort": reasoning_effort,
                    "temp": temp,
                    "presence_penalty": presence_penalty,
                    "use_vllm": use_vllm,
                    "session": session,
                },
                env_path=self.env_path,
            )
            return eff, ""
        except Exception as exc:
            return None, str(exc)

    def _set_status(self, message: str, *, is_error: bool = False) -> None:
        st = self.query_one("#status-line", Static)
        st.update(message)
        st.set_class(is_error, "error")

    def _refresh_telemetry(self) -> None:
        eff, err = self._collect_config_from_widgets()
        box = self.query_one("#telemetry-box", Container)
        if err or eff is None:
            box.set_class(True, "oom")
            box.set_class(False, "tight")
            self.query_one("#vram-summary", Static).update(f"Invalid value: {err}")
            self.query_one("#speed-summary", Static).update("")
            self.query_one("#cli-preview", Static).update("")
            return

        self.cfg = eff
        est = colab_config.estimate_vram_and_speed(eff)
        pct = min(100.0, max(0.0, (est["estimated_vram_gb"] / max(1.0, est["usable_vram_gb"])) * 100.0))

        box.set_class(est["status"] == "TIGHT", "tight")
        box.set_class(est["status"] == "OOM_RISK", "oom")
        self.query_one("#vram-bar", ProgressBar).update(progress=pct)

        vram_line = (
            f"GPU: {est['gpu_label']} | VRAM: {est['estimated_vram_gb']:.2f} / {est['usable_vram_gb']:.1f} GiB "
            f"(headroom {est['headroom_gb']:+.2f} GiB — {est['status']})"
        )
        if est["ram_warning"]:
            vram_line += f"\nWARNING: {est['ram_warning']}"
        self.query_one("#vram-summary", Static).update(vram_line)

        speed_line = (
            f"Est. Decode: {est['est_tps_range']} | MTP: {'ON' if eff.enable_mtp else 'OFF'} | "
            f"Reasoning: {eff.reasoning_effort} | Slots: {eff.parallel}"
        )
        self.query_one("#speed-summary", Static).update(speed_line)
        self.query_one("#cli-preview", Static).update(f"CLI: {colab_config.build_cli_preview(eff)}")

    @on(Select.Changed, "#sel-profile")
    def _on_profile_changed(self, event: Select.Changed) -> None:
        if self._suppress_events or event.value is Select.BLANK:
            return
        self._apply_profile_defaults_to_widgets(str(event.value))
        self._set_status(f"Loaded defaults for profile '{event.value}'. Press Ctrl+S to save.")

    @on(Select.Changed)
    def _on_any_select_changed(self, event: Select.Changed) -> None:
        if self._suppress_events or event.select.id == "sel-profile":
            return
        self._refresh_telemetry()

    @on(Switch.Changed)
    def _on_any_switch_changed(self, _event: Switch.Changed) -> None:
        if self._suppress_events:
            return
        self._refresh_telemetry()

    @on(Input.Changed)
    def _on_any_input_changed(self, _event: Input.Changed) -> None:
        if self._suppress_events:
            return
        self._refresh_telemetry()

    def _save_to_env(self) -> bool:
        eff, err = self._collect_config_from_widgets()
        if err or eff is None:
            self._set_status(f"Cannot save — fix invalid field: {err}", is_error=True)
            return False
        colab_config.upsert_env_vars(self.env_path, eff.to_env_overrides())
        self.cfg = eff
        self._set_status(f"Saved Colab config to {self.env_path} ({eff.profile} / {eff.quant} / ctx={eff.ctx_size}).")
        return True

    def action_save_config(self) -> None:
        self._save_to_env()

    def action_save_and_launch(self) -> None:
        if self._save_to_env():
            self.exit("launch")

    def action_reset_profile(self) -> None:
        profile = str(self.query_one("#sel-profile", Select).value)
        colab_config.reset_env_overrides(self.env_path, profile=profile)
        self._apply_profile_defaults_to_widgets(profile)
        self._set_status(f"Reset {self.env_path} overrides to clean '{profile}' defaults.")

    def action_quit_app(self) -> None:
        self.exit(None)

    @on(Button.Pressed, "#btn-save")
    def _btn_save(self) -> None:
        self.action_save_config()

    @on(Button.Pressed, "#btn-launch")
    def _btn_launch(self) -> None:
        self.action_save_and_launch()

    @on(Button.Pressed, "#btn-reset")
    def _btn_reset(self) -> None:
        self.action_reset_profile()

    @on(Button.Pressed, "#btn-quit")
    def _btn_quit(self) -> None:
        self.action_quit_app()


def main() -> int:
    parser = argparse.ArgumentParser(description="Launch interactive Colab Qwen 4 Terminal UI")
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
        print("\n[tui] Config saved! Launching Colab Qwen 4 server ...\n")
        os.execv(
            sys.executable,
            [sys.executable, str(SCRIPT_DIR / "colab_remote.py"), "--env-file", str(args.env_file), "up"],
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
