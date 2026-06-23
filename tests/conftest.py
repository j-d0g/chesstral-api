"""Shared pytest fixtures and helpers for the ChessGPT API test suite.

The application adds ``src`` to ``sys.path`` at runtime (see src/main.py and the
per-engine ``sys.path`` manipulation). ``pytest.ini`` sets ``pythonpath = src``
so that ``import core``/``import engines`` resolve here as well, but we also add
it defensively in case the tests are invoked without the ini being picked up.
"""

import asyncio
import os
import shutil
import sys

import pytest

_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)


def run_async(coro):
    """Run an async coroutine to completion from a synchronous test.

    Avoids a hard dependency on pytest-asyncio (which is not installed in the
    target environment) while still exercising the engines' ``async def`` APIs.
    """
    return asyncio.run(coro)


def stockfish_path():
    """Return the path to a stockfish binary if one is installed, else None."""
    candidates = [
        "stockfish",
        "/usr/local/bin/stockfish",
        "/opt/homebrew/bin/stockfish",
        "/usr/bin/stockfish",
    ]
    for candidate in candidates:
        resolved = shutil.which(candidate) if os.path.basename(candidate) == candidate else (
            candidate if os.path.exists(candidate) else None
        )
        if resolved:
            return resolved
    return None


# A reusable skip marker for tests that genuinely require the stockfish binary,
# which is an external dependency not installable from the test harness.
no_stockfish = pytest.mark.skipif(
    stockfish_path() is None,
    reason="stockfish binary not installed (external dependency)",
)
