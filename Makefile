# Works with GNU make on Linux, macOS and Git Bash.
VENV ?= $(if $(filter Windows_NT,$(OS)),.venv,.venv-linux)
PY ?= $(if $(filter Windows_NT,$(OS)),$(if $(wildcard $(VENV)/Scripts/python.exe),$(VENV)/Scripts/python.exe,python),$(if $(wildcard $(VENV)/bin/python),$(VENV)/bin/python,python3))
CONFIG ?= experiments/smoke.yaml
.DEFAULT_GOAL := help
.PHONY: help install test lint demo data smoke serve eval report hardware

help:     ## Show this list
	@echo "Patchwork: a coding agent, and a tool that tells you whether a change to an agent helped."
	@echo "Start with: make install, then make demo"
	@echo
	@grep -E '^[a-z]+: .*##' $(MAKEFILE_LIST) | sed 's/: *## */\t/' | sort
	@echo
	@echo "More: patchwork --help (daily use), python -m patchwork.lab --help (this project's experiments)"
install:  ## Create .venv and install (needs Python 3.11+)
	python3 -m venv $(VENV) || python -m venv $(VENV)
	$(MAKE) _install
_install:
	$(PY) -m pip install -q -e ".[dev,data]"
test:     ## Run all tests, no Docker or model needed
	$(PY) -m pytest -q
lint:     ## Check style
	$(PY) -m ruff check src tests
demo:     ## Compare two agents on 5 toy tasks, offline, and write demo.html
	$(PY) -m patchwork.cli compare --demo --html demo.html
data:     ## Download the pinned task data (about 3 MB)
	$(PY) -m patchwork.lab download
smoke:    ## Check that Docker isolates commands on this machine
	$(PY) -m patchwork.lab smoke
serve:    ## Start the local model server (needs the files in data/)
	$(PY) -m patchwork.lab serve
eval:     ## Show the cost of CONFIG=...; add YES=--yes to run it
	$(PY) -m patchwork.lab run --config $(CONFIG) $(YES)
report:   ## Rebuild report.html from the results in runs/
	$(PY) -m patchwork.cli report --output report.html
hardware: ## Inspect host and workspace resource limits without installing packages
	PYTHONPATH=src $(PY) -m patchwork.hardware
