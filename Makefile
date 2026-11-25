# cutscene developer commands. Every target runs through uv, so the locked
# environment in .venv is the one that gets used.

UV ?= uv
RUN := $(UV) run

# Import the package from the source tree whether or not the editable install's
# .pth file is being read (see AGENTS.md, "If import cutscene fails").
export PYTHONPATH := $(CURDIR)/src$(if $(PYTHONPATH),:$(PYTHONPATH))

.DEFAULT_GOAL := help
.PHONY: help sync unhide srcpath nosync-venv check lint types schema-check docs-check scan test test-fast fmt schema demo clean

help:
	@echo "make sync         install the locked environment with every extra"
	@echo "make unhide       macOS: make the environment's .pth files readable again"
	@echo "make nosync-venv  macOS with iCloud sync: keep the environment where iCloud leaves it alone"
	@echo "make check        ruff, mypy, the schema files, the generated docs and the privacy scan"
	@echo "make test         the whole test suite"
	@echo "make test-fast    the tests that take under 10 seconds each"
	@echo "make fmt          format the code and apply safe lint fixes"
	@echo "make schema       regenerate the JSON Schema files under schema/"
	@echo "make demo         run the whole loop on the sample set"
	@echo "make clean        delete caches and build output"

sync:
	$(UV) sync --all-extras
	@$(MAKE) --no-print-directory unhide srcpath

# Make "import cutscene" find the source tree even when the editable install's
# .pth file is not read: write a sitecustomize.py into the environment that
# puts src on the path. The file is local to the environment and not tracked.
srcpath:
	@$(UV) run --no-sync python -c "import pathlib, sysconfig; \
p = pathlib.Path(sysconfig.get_paths()['purelib']) / 'sitecustomize.py'; \
p.write_text('# Written by make srcpath. Puts the checkout on the path; see AGENTS.md.\\nimport os, sys\\n_src = ' + repr('$(CURDIR)/src') + '\\nif os.path.isdir(_src) and _src not in sys.path:\\n    sys.path.insert(0, _src)\\n'); \
print('wrote', p.name, 'into the environment')"

# macOS only: clear the hidden flag from the environment's .pth files.
unhide:
	@if command -v chflags >/dev/null 2>&1; then \
		chflags nohidden .venv/lib/python*/site-packages/*.pth 2>/dev/null || true; \
	fi

# macOS with iCloud Desktop or Documents sync: move the environment into a
# folder iCloud leaves alone and link .venv to it, so its .pth files stay
# readable. Safe to run twice.
nosync-venv:
	@if [ -d .venv ] && [ ! -L .venv ]; then \
		mv .venv venv.nosync && ln -s venv.nosync .venv && echo "moved .venv to venv.nosync"; \
	fi
	@$(MAKE) --no-print-directory unhide

check: lint types schema-check docs-check scan

lint:
	$(RUN) ruff check .
	$(RUN) ruff format --check .

types:
	$(RUN) mypy

schema-check:
	$(RUN) cutscene schema --check

# The generated blocks in docs/ and the demo figures the README quotes.
docs-check:
	$(RUN) python docs/internals/generate.py --check
	$(RUN) python docs/internals/check_demo_quotes.py

scan:
	$(RUN) cutscene scan

test:
	$(RUN) pytest

test-fast:
	$(RUN) pytest -m "not slow"

fmt:
	$(RUN) ruff format .
	$(RUN) ruff check --fix .

# The checkout's own schema folder is not under any output root, so this calls
# the catalog directly; "cutscene schema --write DIR" writes inside the roots.
schema:
	$(RUN) python -c "from cutscene.config import data_dir; from cutscene.schemas import catalog; print(len(catalog.write_all(data_dir('schema'))), 'schema files written')"

demo:
	$(RUN) cutscene demo

clean:
	rm -rf .build build dist .pytest_cache .mypy_cache .ruff_cache
	find . -name __pycache__ -type d -not -path "./.venv/*" -not -path "./venv.nosync/*" -prune -exec rm -rf {} +
