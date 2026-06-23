"""Unit tests for shared engine logic in engines.base.ChessEngine.

Covers prompt construction, move extraction/validation, the retry temperature
schedule, and the shared reprompt loop (with a stub _make_api_call). These are
characterization tests asserting the current correct behavior of move parsing
and legality checks.
"""

import chess
import pytest

from conftest import run_async
from engines.base import ChessEngine
from core.types import MoveRequest, EngineType


class _StubEngine(ChessEngine):
    """Minimal concrete engine to exercise base-class helpers.

    ``_make_api_call`` returns canned responses from a queue so the shared
    reprompt loop can be driven deterministically without any network access.
    """

    def __init__(self, responses=None):
        super().__init__("stub")
        self._responses = list(responses or [])
        self.calls = []

    async def get_move(self, request):  # pragma: no cover - not used directly
        raise NotImplementedError

    async def initialize(self):
        pass

    async def shutdown(self):
        pass

    async def _make_api_call(self, prompt, system_msg, temperature):
        self.calls.append((prompt, system_msg, temperature))
        if not self._responses:
            raise AssertionError("no more canned responses")
        return self._responses.pop(0)


def test_extract_valid_san_move():
    board = chess.Board()
    engine = _StubEngine()
    assert engine.extract_and_validate_move("e4", board) == "e4"


def test_extract_move_from_noisy_response():
    board = chess.Board()
    engine = _StubEngine()
    # The move is embedded in chatter; extraction should still find Nf3.
    assert engine.extract_and_validate_move("I think the best move is Nf3.", board) == "Nf3"


def test_extract_uci_like_move_accepted():
    board = chess.Board()
    engine = _StubEngine()
    # python-chess's parse_san is lenient and accepts UCI-style coordinates
    # like "e2e4"; the extractor returns the original token unchanged. This
    # characterizes the current behavior (no SAN normalization for UCI input
    # that parse_san already accepts).
    assert engine.extract_and_validate_move("e2e4", board) == "e2e4"


def test_extract_rejects_illegal_move():
    board = chess.Board()
    engine = _StubEngine()
    with pytest.raises(ValueError):
        # e5 is not legal for white on the opening move.
        engine.extract_and_validate_move("e5", board)


def test_extract_ambiguous_move_raises():
    # Two white knights (a1, c1) can both reach b3 -> "Nb3" is ambiguous.
    board = chess.Board("4k3/8/8/8/8/8/8/N1N1K3 w - - 0 1")
    engine = _StubEngine()
    with pytest.raises(ValueError) as exc:
        engine.extract_and_validate_move("Nb3", board)
    assert "Ambiguous" in str(exc.value)


def test_build_prompt_contains_position_and_fen():
    board = chess.Board()
    engine = _StubEngine()
    prompt = engine.build_prompt(board, [])
    assert "White to move" in prompt
    assert board.fen() in prompt


def test_build_prompt_includes_pgn_history():
    board = chess.Board()
    engine = _StubEngine()
    prompt = engine.build_prompt(board, ["e4", "e5", "Nf3"])
    assert "Game so far:" in prompt
    assert "1. e4 e5" in prompt
    assert "2. Nf3" in prompt


def test_build_prompt_notes_check():
    # White king on e1 is in check from the black queen on h4.
    board = chess.Board("4k3/8/8/8/7q/8/8/4K3 w - - 0 1")
    engine = _StubEngine()
    prompt = engine.build_prompt(board, [])
    assert "check" in prompt.lower()


def test_retry_temperature_increases_and_caps():
    engine = _StubEngine()
    base = 0.5
    t0 = engine.calculate_retry_temperature(base, 0, 5)
    t1 = engine.calculate_retry_temperature(base, 1, 5)
    assert t0 == pytest.approx(0.5)
    assert t1 > t0
    # Cap at 1.0 even for high base/attempt.
    assert engine.calculate_retry_temperature(0.95, 4, 5) == pytest.approx(1.0)


def test_reprompt_loop_returns_first_valid_move():
    board = chess.Board()
    engine = _StubEngine(responses=["e4"])
    request = MoveRequest(fen=board.fen(), pgn=[], engine=EngineType.OPENAI, temperature=0.7)
    move, raw, thoughts = run_async(engine.reprompt_loop(board, request))
    assert move == "e4"
    assert raw == "e4"
    assert "stub" in thoughts


def test_reprompt_loop_retries_after_illegal_move():
    board = chess.Board()
    # First response illegal, second legal -> loop should recover.
    engine = _StubEngine(responses=["e5", "Nf3"])
    request = MoveRequest(fen=board.fen(), pgn=[], engine=EngineType.OPENAI, temperature=0.7)
    move, raw, _ = run_async(engine.reprompt_loop(board, request))
    assert move == "Nf3"
    assert len(engine.calls) == 2
    # The retry prompt should carry the prior error message forward.
    assert "Original position" in engine.calls[1][0]


def test_reprompt_loop_raises_after_exhausting_retries():
    board = chess.Board()
    engine = _StubEngine(responses=["e5", "e6", "e7"])
    request = MoveRequest(fen=board.fen(), pgn=[], engine=EngineType.OPENAI, temperature=0.7)
    with pytest.raises(Exception):
        run_async(engine.reprompt_loop(board, request, max_retries=3))
