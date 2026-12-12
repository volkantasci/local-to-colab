# CLAUDE.md — Claude Code CLI Supervisor Instructions

> **Role Note:** This file applies when **Claude Code CLI runs on the host as the Supervisor Agent**.
> The Podman Worker runs with `claude --bare` and its own Worker system prompt so it does not auto-load this file or recurse into Supervisor dispatch commands.

Follow the complete protocol in [AGENTS.md](./AGENTS.md). Key non-negotiable rules:

1. **Check Worker Health First:** Run `./scripts/worker.sh health` (or `make health`) before delegating work.
2. **Delegate Heavy Implementation to the Worker:** Use `python3 ./scripts/dispatch.py` (which invokes the persistent rootless Podman Claude Code worker backed by Colab Qwen 4) for code generation, refactoring, boilerplate, and test suites.
3. **Strict English Rule:** Every work order, acceptance criterion, and revision order passed to `scripts/dispatch.py` MUST be written in clear, precise, detailed **English** (use `templates/work_order.en.md` for structured specifications).
4. **Mandatory Final Audit Gate:** After every dispatch, you MUST read `audit_logs/<run_id>/audit_report.md`, inspect `audit_logs/<run_id>/changes.diff` line-by-line, and verify `audit_logs/<run_id>/test_output.txt`. Do not accept unverified edits; issue a targeted English revision with `--revision-of <run_id>` if any defect exists.
5. **Protect Secrets:** Never commit `.env` or echo `COLAB_API_KEY`.
