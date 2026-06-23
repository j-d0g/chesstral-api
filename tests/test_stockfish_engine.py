"""Unit tests for StockfishEngine (B-15).

The stockfish binary is an external dependency that is not installable from the
test harness, so:
  * get_move / evaluate are tested with a mocked engine object (no binary), and
  * initialize() against a real binary is skipped unless one is installed.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import chess
import pytest

from conftest import run_async, no_stockfish
from core.types import MoveRequest, EvaluationRequest, EngineType
from engines.stockfish_engine import StockfishEngine


class _FakeScore:
    def __init__(self, cp=None, mate=None):
        self._cp = cp
        self._mate = mate

    def is_mate(self):
        return self._mate is not None

    def mate(self):
        return self._mate

    def score(self):
        return self._cp


def test_stockfish_get_move_returns_san():
    engine = StockfishEngine()
    fake = MagicMock()
    board = chess.Board()
    best = chess.Move.from_uci("e2e4")
    fake.play.return_value = SimpleNamespace(move=best)
    engine.engine = fake

    request = MoveRequest(
        fen=board.fen(), pgn=[], engine=EngineType.STOCKFISH, temperature=0.0
    )
    response = run_async(engine.get_move(request))
    assert response.move == "e4"
    assert fake.play.called


def test_stockfish_evaluate_centipawns():
    engine = StockfishEngine()
    fake = MagicMock()
    board = chess.Board()
    pv = [chess.Move.from_uci("e2e4"), chess.Move.from_uci("e7e5")]
    # analyse returns a list (multipv) of info dicts.
    info = {
        "score": SimpleNamespace(relative=_FakeScore(cp=55)),
        "depth": 12,
        "nodes": 1000,
        "time": 0.5,
        "pv": pv,
    }
    fake.analyse.return_value = [info]
    engine.engine = fake

    request = EvaluationRequest(fen=board.fen(), depth=12)
    response = run_async(engine.evaluate(request))
    # 55 centipawns -> 0.55 pawns.
    assert response.evaluation == pytest.approx(0.55)
    assert response.best_move == "e4"
    assert response.analysis["depth"] == 12


def test_stockfish_evaluate_mate_score():
    engine = StockfishEngine()
    fake = MagicMock()
    board = chess.Board()
    info = {
        "score": SimpleNamespace(relative=_FakeScore(mate=3)),
        "depth": 10,
        "nodes": 500,
        "time": 0.2,
        "pv": [chess.Move.from_uci("e2e4")],
    }
    fake.analyse.return_value = [info]
    engine.engine = fake

    request = EvaluationRequest(fen=board.fen(), depth=10)
    response = run_async(engine.evaluate(request))
    # Positive mate -> +1000.
    assert response.evaluation == 1000.0


def test_stockfish_get_move_error_wrapped():
    engine = StockfishEngine()
    fake = MagicMock()
    fake.play.side_effect = RuntimeError("engine died")
    engine.engine = fake
    request = MoveRequest(
        fen=chess.Board().fen(), pgn=[], engine=EngineType.STOCKFISH, temperature=0.0
    )
    with pytest.raises(Exception) as exc:
        run_async(engine.get_move(request))
    assert "Stockfish engine error" in str(exc.value)


@no_stockfish
def test_stockfish_initialize_with_real_binary():
    # Only runs if a stockfish binary is actually installed.
    engine = StockfishEngine()
    run_async(engine.initialize())
    assert engine.engine is not None
    run_async(engine.shutdown())
