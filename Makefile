.PHONY: install train test lint format serve app docker-build clean

PYTHON ?= .venv/bin/python
PYTEST ?= .venv/bin/pytest
RUFF ?= .venv/bin/ruff
UVICORN ?= .venv/bin/uvicorn
STREAMLIT ?= .venv/bin/streamlit

install:
	$(PYTHON) -m pip install -e ".[dev]"

train:
	$(PYTHON) -m rl_policy_lab.cli benchmark --seeds 42 7 123

test:
	$(PYTEST)

lint:
	$(RUFF) check src tests app

format:
	$(RUFF) format src tests app

serve:
	$(UVICORN) rl_policy_lab.api:app --host 0.0.0.0 --port 8000 --reload

app:
	$(STREAMLIT) run app/streamlit_app.py

docker-build:
	docker build -t rl-policy-lab:latest .

clean:
	rm -rf .pytest_cache .ruff_cache build dist *.egg-info
