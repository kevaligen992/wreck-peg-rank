"""Pytest bootstrap: make the ``src`` layout importable without setting PYTHONPATH.

The documented unittest entry point already uses ``PYTHONPATH=src``; this conftest
only additionally covers bare ``pytest`` invocations from the repository root.
"""

import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parent / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
