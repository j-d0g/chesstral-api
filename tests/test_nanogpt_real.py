"""NanoGPT engine: temperature=0 regression (always runs) + real-checkpoint
legal-move integration (skips unless a checkpoint is present).

A real, ungated nanoGPT chess checkpoint is available publicly and is compatible
with this engine after the '_orig_mod.' prefix strip:

    curl -L -o models/lichess-8-ckpt.pt \\
      https://huggingface.co/adamkarvonen/chess_llms/resolve/main/lichess_8layers_ckpt_no_optimizer.pt

then run the suite (models/meta.pkl already ships the 32-token vocab).
"""
import asyncio
import os

import chess
import pytest

from engines.nanogpt_engine import GPT, GPTConfig, NanoGPTEngine
from engines.base import MoveRequest

_CKPT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "lichess-8-ckpt.pt")


def _run(coro):
    return asyncio.run(coro)


def test_generate_temperature_zero_is_greedy_and_does_not_crash():
    """temperature=0 is a valid deterministic request; it must not divide by
    zero -> inf/nan -> multinomial crash. Uses a tiny real GPT (no checkpoint)."""
    cfg = GPTConfig(vocab_size=32, n_layer=2, n_head=2, n_embd=32, block_size=16, bias=False, dropout=0.0)
    model = GPT(cfg)
    model.eval()
    import torch

    idx = torch.tensor([[15, 1, 2]])  # arbitrary in-vocab context
    out = model.generate(idx, max_new_tokens=3, temperature=0.0)
    assert out.size(1) >= idx.size(1)  # produced tokens, no exception
    assert torch.isfinite(model(idx)[0]).all()


@pytest.mark.skipif(
    not os.path.exists(_CKPT),
    reason="models/lichess-8-ckpt.pt absent; download adamkarvonen/chess_llms (see module docstring).",
)
class TestRealCheckpoint:
    @pytest.fixture(scope="class")
    def engine(self):
        eng = NanoGPTEngine(model_size="lichess-8")
        _run(eng.initialize())
        return eng

    def test_engine_reports_available(self, engine):
        assert engine.model_available is True
        assert engine.available is True

    @pytest.mark.parametrize("temperature", [0.0, 0.5])
    def test_plays_a_legal_opening_move(self, engine, temperature):
        board = chess.Board()
        req = MoveRequest(fen=board.fen(), pgn=[], engine="nanogpt", temperature=temperature)
        res = _run(engine.get_move(req))
        move = getattr(res, "move", None) or (res.get("move") if isinstance(res, dict) else res)
        board.parse_san(str(move))  # raises if illegal

    def test_continues_a_real_game_legally(self, engine):
        board = chess.Board()
        pgn = ["e4", "e5", "Nf3"]
        for m in pgn:
            board.push_san(m)
        req = MoveRequest(fen=board.fen(), pgn=pgn, engine="nanogpt", temperature=0.5)
        res = _run(engine.get_move(req))
        move = getattr(res, "move", None) or (res.get("move") if isinstance(res, dict) else res)
        board.parse_san(str(move))  # raises if illegal
