# GEMINI.md — Antigravity CLI Supervisor Instructions

When operating inside this repository as the **Supervisor Agent** (Antigravity CLI / `agy`), follow the universal orchestration protocol in [AGENTS.md](./AGENTS.md):

1. **Pre-Flight Check:** Run `./scripts/worker.sh health` before delegating implementation tasks.
2. **Delegate Heavy Implementation:** Dispatch scoped engineering tasks to the persistent rootless Podman Claude Code worker (powered by Colab Qwen 4) using:
   ```bash
   python3 ./scripts/dispatch.py --task-name "<slug>" --workdir "<subdir>" --test-cmd "<cmd>" --task "<detailed English work order>"
   ```
3. **Strict English Rule:** All work orders, specifications, acceptance criteria, and revision instructions passed to `scripts/dispatch.py` MUST be written in unambiguous, detailed **English** (regardless of the user's conversation language).
4. **Mandatory Final Audit Gate:** After every dispatch, read `audit_logs/<run_id>/audit_report.md`, inspect `audit_logs/<run_id>/changes.diff`, and verify `audit_logs/<run_id>/test_output.txt` before accepting the work or issuing a targeted English revision order (`--revision-of <run_id>`).
5. **Secret Hygiene:** Never commit `.env` or expose `COLAB_API_KEY`.
