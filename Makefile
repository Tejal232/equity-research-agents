PYTHON ?= python3
VENV ?= .venv
BIN := $(VENV)/bin

.PHONY: install dev run test test-all lint type format docker-up docker-down model demo clean

$(VENV)/bin/python:
	$(PYTHON) -m venv $(VENV)
	$(BIN)/pip install --upgrade pip

install: $(VENV)/bin/python
	$(BIN)/pip install -r requirements.txt

dev: $(VENV)/bin/python
	$(BIN)/pip install -e ".[dev,ml]"

run:
	$(BIN)/uvicorn equity_agents.api.main:app --reload --port 8000

# Offline suite only (excludes network/llm markers, per pyproject addopts).
test:
	$(BIN)/pytest -q

test-all:
	$(BIN)/pytest -q -m ""

lint:
	$(BIN)/ruff check src tests

format:
	$(BIN)/ruff format src tests

type:
	$(BIN)/mypy src/equity_agents

docker-up:
	docker compose up --build -d

docker-down:
	docker compose down

# One-time, free: pull the 7B chat model into the ollama volume.
model:
	docker compose exec ollama ollama pull qwen2.5:7b-instruct

# End-to-end run against a live EDGAR + local model (needs docker-up).
demo:
	$(BIN)/python -m equity_agents.__main__ demo --ticker AAPL

clean:
	rm -rf .pytest_cache .ruff_cache .mypy_cache $(VENV) build dist *.egg-info
