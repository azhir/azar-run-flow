IMAGE=azar-run-flow

.PHONY: build shell test smoke mlflow conda-env clean venv test-local test-fast demo demo-offline

build:
	docker build -t $(IMAGE) .

shell:
	docker run --rm -it \
		-v "$(PWD)":/app \
		$(IMAGE)

test:
	docker run --rm \
		-v "$(PWD)":/app \
		$(IMAGE) \
		pytest -q

smoke:
	docker run --rm \
		-v "$(PWD)":/app \
		$(IMAGE) \
		python examples/basic.py

mlflow:
	docker run --rm -it \
		-p 5001:5000 \
		-v "$(PWD)":/app \
		$(IMAGE) \
		mlflow ui \
			--host 0.0.0.0 \
			--port 5000 \
			--backend-store-uri sqlite:///mlflow.db

conda-env:
	conda env create -f environment.yml

clean:
	-docker image rm $(IMAGE)
	rm -f mlflow.db
	rm -rf mlartifacts mlruns outputs multirun

# ---------------------------------------------------------------------------
# Local workflow (uv-managed Python 3.12 in .venv; state in ./.azar).
DEMO_PROTOCOL=examples/synthetic_research/protocol.yaml

venv:
	uv sync --locked --extra dev

test-local:
	uv run pytest -q

test-fast:
	uv run pytest -q -m "not slow"

# Claude Code agent, orchestrated by Prefect (temporary local Prefect server).
demo:
	uv run azar-research run $(DEMO_PROTOCOL) --agent claude --prefect

# Deterministic offline agent: no Prefect, no API usage.
demo-offline:
	uv run azar-research run $(DEMO_PROTOCOL) --agent heuristic
