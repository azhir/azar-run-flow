# Local workflow: uv-managed Python 3.12 in .venv; all state in ./.azar (see CLAUDE.md).
export MLFLOW_TRACKING_URI ?= sqlite:///$(CURDIR)/.azar/mlflow.db
export AZAR_HOME ?= $(CURDIR)/.azar

.PHONY: venv test test-fast example ui ui-tailscale worker status

venv:
	uv sync --locked --extra dev

test:
	uv run pytest -q

test-fast:
	uv run pytest -q -m "not slow"

example:
	cd .azar && uv run python ../examples/hydra_app/train.py

ui:
	uv run azar ui

ui-tailscale:
	uv run azar ui --tailscale

worker:
	uv run azar worker

status:
	uv run azar status
