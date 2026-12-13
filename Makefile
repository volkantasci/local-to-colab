.PHONY: help check-env build up down restart status health shell logs smoke-test dispatch rebuild-notebook colab-up colab-status colab-logs colab-down colab-tui colab-config test install-global watch index

WORKER := ./scripts/worker.sh
PYTHON := $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)

help:
	@echo "Local-to-Colab Hybrid AI Coding Orchestrator"
	@echo "  make check-env          Verify local tools, rootless Podman, and auth"
	@echo "  make test               Run local orchestrator unit tests"
	@echo "  make build              Build the persistent rootless Podman worker image"
	@echo "  make up                 Start the persistent worker container"
	@echo "  make down               Stop and remove the worker container"
	@echo "  make restart            Recreate the worker container (reloads .env)"
	@echo "  make status             Show worker container state & Claude Code version"
	@echo "  make health             Verify Podman worker + Colab Qwen 4 /health"
	@echo "  make shell              Attach interactive bash shell inside worker container"
	@echo "  make logs               Show worker container logs"
	@echo "  make colab-up           Auto-provision Colab GPU, boot Qwen 4 & sync .env (google-colab-cli)"
	@echo "  make colab-status       Check remote Colab session & worker health"
	@echo "  make colab-logs         Tail remote Colab backend/proxy/tunnel logs"
	@echo "  make colab-down         Stop & release the remote Colab GPU VM"
	@echo "  make colab-tui          Launch interactive Terminal UI for Colab Qwen 4 config"
	@echo "  make colab-config       Show effective Colab config & VRAM estimate table"
	@echo "  make watch              Watch live Qwen 4 worker transcript (read-only)"
	@echo "  make index              Rebuild audit_logs/INDEX.md run dashboard"
	@echo "  make install-global     Install global qwen4-worker CLI & agy/claude/opencode skills"
	@echo "  make smoke-test         Run Phase 4 auth, SSE streaming & tool-calling tests"
	@echo "  make rebuild-notebook   Regenerate colab/qwen4_colab_server.ipynb from source"
	@echo "  make dispatch TASK='...' [WORKDIR=.] [TEST_CMD='...']"

check-env:
	@./scripts/check_env.sh

test:
	@$(PYTHON) -m pytest -q tests/test_orchestrator.py

build:
	@$(WORKER) build

up:
	@$(WORKER) up

down:
	@$(WORKER) down

restart:
	@$(WORKER) restart

status:
	@$(WORKER) status

health:
	@$(WORKER) health

shell:
	@$(WORKER) shell

logs:
	@$(WORKER) logs

colab-up:
	@$(PYTHON) ./scripts/colab_remote.py up $(if $(PROFILE),--profile "$(PROFILE)",)

colab-status:
	@$(PYTHON) ./scripts/colab_remote.py status

colab-logs:
	@$(PYTHON) ./scripts/colab_remote.py logs

colab-down:
	@$(PYTHON) ./scripts/colab_remote.py down

colab-tui:
	@$(PYTHON) ./scripts/colab_tui.py

colab-config:
	@$(PYTHON) ./scripts/colab_remote.py config show

watch:
	@$(PYTHON) ./scripts/watch.py --all

index:
	@$(PYTHON) ./scripts/index_runs.py

install-global:
	@./scripts/install_global.sh

smoke-test:
	@$(PYTHON) ./scripts/smoke_test.py

rebuild-notebook:
	@$(PYTHON) ./scripts/build_notebook.py

dispatch:
	@test -n "$(TASK)" || (echo "Usage: make dispatch TASK='Clear English work order...' [WORKDIR=.] [TEST_CMD='pytest -q']"; exit 2)
	@$(PYTHON) ./scripts/dispatch.py --task "$(TASK)" --workdir "$(or $(WORKDIR),.)" $(if $(TEST_CMD),--test-cmd "$(TEST_CMD)",) $(if $(TASK_NAME),--task-name "$(TASK_NAME)",)
