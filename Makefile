# Makefile — emendo
#
# `make` re-installs editable and runs the unit suite. That is the loop.
#
# EDITABLE BY DEFAULT. A non-editable install copies sources into site-packages,
# so an edit has no effect until the next install — which is a silent failure:
# tests run against stale code and report a result that looks real. Editable
# links the source tree instead, so `install` is needed only when dependencies
# or entry points change, not after every edit.

PY      ?= python3
PIP     := $(PY) -m pip
PYTEST  := $(PY) -m pytest

.DEFAULT_GOAL := check
.PHONY: check install test unit integration slow clean fresh

## Install editable, with dev extras. Idempotent; safe to re-run.
install:
	$(PIP) install -e '.[dev]'

## The default loop: install, then the fast suite.
check: install unit

## Everything, including third-party integration checks.
test: install
	clear & $(PYTEST) -q

## Fast suite. Excludes anything needing a third-party package (§1.3 —
## the unit suite must stay runnable with the generation half uninstalled).
unit: install
	$(PYTEST) -q -m 'not integration'

## Only the integration checks — pygeomag epoch agreement, etc.
integration: install
	$(PYTEST) -q -m integration

## Drop caches. The reason this target exists: a stale __pycache__ is
## indistinguishable from a failed edit, and that costs more time to diagnose
## than it does to prevent.
clean:
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	find . -type d -name '*.egg-info' -prune -exec rm -rf {} +
	rm -rf .pytest_cache

## Nuclear: clean, reinstall, full suite. For when a result is not believed.
fresh: clean install test