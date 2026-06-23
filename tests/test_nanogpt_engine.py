"""Unit tests for NanoGPTEngine (B-14) and the availability fix (B-19).

The real model needs a multi-megabyte .pt checkpoint that is not present in the
test environment, so we never load it. Instead we stub the encode/decode/model
hooks so get_move returns a deterministic legal move, and we cover the
availability semantics that the B-19 fix establishes.
"""

import os

import chess
import pytest

from conftest import run_async
from core.types import MoveRequest, EngineType
from engines.nanogpt_engine import NanoGPTEngine


# ---------------------------------------------------------------------------
# B-19: availability must reflect a real checkpoint load.
# ---------------------------------------------------------------------------

def test_available_false_before_load():
    engine = NanoGPTEngine("small-16")
    # Fresh engine has loaded no checkpoint -> not available.
    assert engine.model_available is False
    assert engine.available is False


def test_available_mirrors_model_available():
    engine = NanoGPTEngine("small-16")
    engine.model_available = True
    assert engine.available is True
    engine.model_available = False
    assert engine.available is False


def test_initialize_without_checkpoint_stays_unavailable(monkeypatch, tmp_path):
    # Run from a directory with no checkpoint files anywhere on the search paths.
    monkeypatch.chdir(tmp_path)
    engine = NanoGPTEngine("nonexistent-model")
    run_async(engine.initialize())
    assert engine.available is False
    assert engine.model_available is False


def test_factory_getattr_uses_available_property():
    # The factory reads availability via getattr(engine, 'available', True).
    # Confirm a not-loaded nanogpt is reported False (the B-19 regression guard:
    # the bug was that 'available' was missing so getattr returned the default
    # True even with no checkpoint).
    engine = NanoGPTEngine("small-16")
    assert getattr(engine, "available", True) is False


# ---------------------------------------------------------------------------
# B-14: get_move returns a legal move with a stubbed (tiny) model.
# ---------------------------------------------------------------------------

class _StubModel:
    """Stand-in for the GPT model: generate() just echoes back the context.

    The engine decodes the generated tokens, strips the prompt, and extracts
    the first move. By making decode return the prompt followed by a chosen
    move token, we deterministically drive a specific move out of the engine.
    """

    def __init__(self, move_text):
        self.move_text = move_text

    def generate(self, context, max_new_tokens, temperature, top_k):
        # Return the context unchanged; the move comes from the decode stub.
        return context


def _install_stub(engine, move_text):
    prompt_marker = ";"
    engine.model_available = True
    engine.model = _StubModel(move_text)
    # encode maps a string to a trivial list of token ids.
    engine.encode = lambda s: [1] * max(len(s), 1)
    # decode returns the formatted prompt followed by the chosen move so the
    # engine's "strip prompt then take first token" logic yields move_text.
    engine.decode = lambda ids: f"{prompt_marker}{move_text} "
    # Make _format_pgn return our marker so len(prompt) matches the decode head.
    engine._format_pgn_exactly_like_original = lambda pgn: prompt_marker


def test_nanogpt_get_move_returns_legal_move():
    engine = NanoGPTEngine("small-16")
    _install_stub(engine, "e4")
    request = MoveRequest(
        fen=chess.Board().fen(), pgn=[], engine=EngineType.NANOGPT, temperature=0.5
    )
    response = run_async(engine.get_move(request))
    assert response.move == "e4"
    assert "small-16" in response.thoughts


def test_nanogpt_get_move_when_unavailable_raises():
    engine = NanoGPTEngine("small-16")
    # model_available defaults to False.
    request = MoveRequest(
        fen=chess.Board().fen(), pgn=[], engine=EngineType.NANOGPT, temperature=0.5
    )
    with pytest.raises(Exception):
        run_async(engine.get_move(request))


def test_nanogpt_format_pgn_empty():
    engine = NanoGPTEngine("small-16")
    assert engine._format_pgn_exactly_like_original([]) == ";"


def test_nanogpt_format_pgn_with_moves():
    engine = NanoGPTEngine("small-16")
    result = engine._format_pgn_exactly_like_original(["e4", "e5", "Nf3"])
    # Move numbers are glued to the move (no space after the dot) and prefixed
    # with the ';' delimiter.
    assert result.startswith(";")
    assert "1.e4" in result
    assert "2.Nf3" in result


def test_nanogpt_extract_move_strips_move_number():
    engine = NanoGPTEngine("small-16")
    # A token like "1.e4" should extract to "e4".
    assert engine._extract_move_exactly_like_original("1.e4 e5") == "e4"
    # A bare move passes through.
    assert engine._extract_move_exactly_like_original("Nf3") == "Nf3"
    # Empty input returns empty string.
    assert engine._extract_move_exactly_like_original("") == ""
