"""Unit tests for EngineFactory, including the B-19 availability bug.

B-19: NanoGPTEngine never set ``self.available``; the factory reads availability
via ``getattr(engine, 'available', True)``, so a nanogpt engine with no
checkpoint was mis-reported as available. With the fix (an ``available``
property mirroring ``model_available``), the factory must report nanogpt
unavailable when no checkpoint loads.
"""

import chess
import pytest

from conftest import run_async
from engines.engine_factory import EngineFactory
from engines.base import ChessEngine
from core.types import MoveRequest, MoveResponse, EngineType


def test_factory_reports_nanogpt_unavailable_without_checkpoint(monkeypatch, tmp_path):
    # No checkpoint on any search path -> nanogpt must be reported unavailable.
    monkeypatch.chdir(tmp_path)
    # Strip frontier API keys so they also report unavailable and the test is
    # hermetic regardless of the developer's environment.
    for key in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GOOGLE_API_KEY", "DEEPSEEK_API_KEY"):
        monkeypatch.delenv(key, raising=False)

    factory = EngineFactory()
    run_async(factory.initialize())

    availability = factory.get_available_engines()
    # This is the core B-19 assertion: nanogpt is NOT available with no model.
    assert availability.get("nanogpt") is False
    assert factory.is_engine_available("nanogpt") is False


def test_factory_is_engine_available_unknown_returns_false():
    factory = EngineFactory()
    assert factory.is_engine_available("does-not-exist") is False


def test_factory_get_engine_unavailable_raises():
    factory = EngineFactory()
    # No engines initialized -> availability map empty -> get_engine raises.
    with pytest.raises(ValueError):
        run_async(factory.get_engine("openai", "gpt-4o-mini"))


def test_factory_reports_available_engine(monkeypatch, tmp_path):
    """An engine that sets available=True is reported available and cached."""
    monkeypatch.chdir(tmp_path)

    class _DummyEngine(ChessEngine):
        def __init__(self):
            super().__init__("dummy")
            self.available = True

        async def initialize(self):
            self.available = True

        async def shutdown(self):
            pass

        async def get_move(self, request):
            board = chess.Board(request.fen)
            return MoveResponse(move=board.san(list(board.legal_moves)[0]))

    async def fake_create(self, engine_type, model=None):
        return _DummyEngine()

    # Limit the engines tested to a single dummy entry.
    monkeypatch.setattr(
        EngineFactory, "_create_engine", fake_create, raising=True
    )

    factory = EngineFactory()
    # Only test the dummy: replace the engine_tests list by patching the method.
    async def fake_test_availability(self):
        engine = await self._create_engine("dummy", None)
        await engine.initialize()
        self._engine_availability["dummy"] = getattr(engine, "available", True)
        await engine.shutdown()

    monkeypatch.setattr(
        EngineFactory, "_test_engine_availability", fake_test_availability, raising=True
    )

    run_async(factory.initialize())
    assert factory.is_engine_available("dummy") is True


def test_factory_create_unknown_engine_raises():
    factory = EngineFactory()
    with pytest.raises(ValueError):
        run_async(factory._create_engine("totally-unknown"))


def test_factory_create_replicate_raises_value_error():
    """T-10: the dead ReplicateEngine branch was removed.

    ``replicate_engine.py`` never existed, so the old ``elif`` branch could only
    ever raise ImportError if reached. With the branch gone, ``replicate`` is
    treated like any other unknown engine and raises ValueError (not
    ImportError).
    """
    factory = EngineFactory()
    with pytest.raises(ValueError):
        run_async(factory._create_engine("replicate"))
