VENV ?= .venv
PY := $(VENV)/bin/python
RUFF := $(VENV)/bin/ruff
MYPY := $(VENV)/bin/mypy

.PHONY: test lint typecheck fmt install

install:
	$(PY) -m pip install -e './serve[api,dev]' -e './train[prep,dev]'

lint:
	$(RUFF) check serve train && $(RUFF) format --check serve train

typecheck:
	cd serve && ../$(MYPY)
	cd train && ../$(MYPY)

test: lint typecheck
	cd serve && ../$(PY) -m pytest
	cd train && ../$(PY) -m pytest

fmt:
	$(RUFF) check --fix serve train && $(RUFF) format serve train
