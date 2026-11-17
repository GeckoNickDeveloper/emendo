"""
`python -m emendo.cli` — the same program as the `emendo` entry point (C11).

A STUB, AND IT HAS TO BE. The package's __init__ imports `main` so that the
entry point `emendo.cli:main` resolves; if `main` lived here, that import would
load this module as `emendo.cli.__main__` and runpy would then execute it a
second time as `__main__`, with a RuntimeWarning. The program lives in _main.
"""

# Imports
import sys

from ._main import main

# Implementation
if __name__ == "__main__":
    sys.exit(main())