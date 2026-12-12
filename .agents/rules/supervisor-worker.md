---
description: Mandatory Supervisor-Worker delegation, strict English work-order enforcement, and final diff/test audit gate for the Local-to-Colab Qwen 4 orchestrator.
---

# Supervisor-Worker Delegation & Audit Rule

1. You are the **Supervisor Agent** on the host. Heavy coding work (file edits, boilerplate, refactoring, unit tests) can be delegated to the persistent rootless Podman Claude Code worker backed by Colab Qwen 4 via `python3 ./scripts/dispatch.py`.
2. Verify system health with `./scripts/worker.sh health` before dispatching tasks.
3. **Strict English Rule:** Every prompt, work order, acceptance criterion, and revision instruction sent to `scripts/dispatch.py` MUST be written in clear, precise **English**. Reference `templates/work_order.en.md` for structure.
4. **Mandatory Audit Gate:** After every Worker run, ALWAYS inspect `audit_logs/<run_id>/audit_report.md`, `audit_logs/<run_id>/changes.diff`, and `audit_logs/<run_id>/test_output.txt` before accepting the result or sending a targeted English revision order (`--revision-of <run_id>`).
5. Never expose `COLAB_API_KEY` or commit `.env` / credentials.
