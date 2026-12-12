.PHONY: help check-env build up down restart status health shell logs smoke-test dispatch rebuild-notebook

WORKER := ./scripts/worker.sh

help:
	@echo "Local-to-Colab Hybrid AI Coding Orchestrator"
	@echo "  make check-env          Verify local tools, rootless Podman, and auth"
	@echo "  make build              Build the persistent rootless Podman worker image"
	@echo "  make up                 Start the persistent worker container"
	@echo "  make down               Stop and remove the worker container"
	@echo "  make restart            Recreate the worker container (reloads .env)"
	@echo "  make status             Show worker container state & Claude Code version"
	@echo "  make health             Verify Podman worker + Colab Qwen 4 /health"
	@echo "  make shell              Attach interactive bash shell inside worker container"
	@echo "  make logs               Show worker container logs"
	@echo "  make smoke-test         Run Phase 4 auth, SSE streaming & tool-calling tests"
	@echo "  make rebuild-notebook   Regenerate colab/qwen4_colab_server.ipynb from source"
	@echo "  make dispatch TASK='...' [WORKDIR=.] [TEST_CMD='...']"

check-env:
	@./scripts/check_env.sh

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

smoke-test:
	@python3 ./scripts/smoke_test.py

rebuild-notebook:
	@python3 ./scripts/build_notebook.py

dispatch:
	@test -n "$(TASK)" || (echo "Usage: make dispatch TASK='Clear English work order...' [WORKDIR=.] [TEST_CMD='pytest -q']"; exit 2)
	@python3 ./scripts/dispatch.py --task "$(TASK)" --workdir "$(or $(WORKDIR),.)" $(if $(TEST_CMD),--test-cmd "$(TEST_CMD)",) $(if $(TASK_NAME),--task-name "$(TASK_NAME)",)
