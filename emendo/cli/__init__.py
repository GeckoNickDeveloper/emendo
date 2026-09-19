"""
The command line.

§2.1 — NOTHING IMPORTS cli. It is a frontend, not a layer: it reaches into every
package and nothing reaches back. It is also the one place exempt from the rule
that nothing internal imports capabilities, for the same reason.
"""

# API
from .__main__ import main

# Export
__all__ = [
    # Functions
    'main',
]