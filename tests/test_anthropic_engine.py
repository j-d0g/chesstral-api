"""Unit tests for AnthropicEngine with the Anthropic SDK mocked (B-16).

The AsyncAnthropic client is replaced with a mock; we assert the request is
built correctly (model, system prompt, max_tokens, temperature clamped) and
that a canned response is parsed into a move.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import chess
import pytest

from conftest import run_async
from core.types import MoveRequest, EngineType
from engines.anthropic_engine import AnthropicEngine


def _message_response(text):
    block = SimpleNamespace(text=text)
    return SimpleNamespace(content=[block])


def _make_engine_with_mock_client(text="e4", model="claude-3-haiku-20240307"):
    engine = AnthropicEngine(model)
    client = MagicMock()
    client.messages.create = AsyncMock(return_value=_message_response(text))
    engine.client = client
    engine.available = True
    return engine, client


def test_anthropic_get_move_parses_response():
    engine, client = _make_engine_with_mock_client(text="e4")
    request = MoveRequest(
        fen=chess.Board().fen(), pgn=[], engine=EngineType.ANTHROPIC, temperature=0.5
    )
    response = run_async(engine.get_move(request))
    assert response.move == "e4"
    assert client.messages.create.await_count == 1


def test_anthropic_request_built_correctly():
    engine, client = _make_engine_with_mock_client(text="Nf3", model="claude-3-haiku-20240307")
    request = MoveRequest(
        fen=chess.Board().fen(), pgn=["e4", "e5"], engine=EngineType.ANTHROPIC, temperature=0.5
    )
    run_async(engine.get_move(request))

    _, kwargs = client.messages.create.call_args
    assert kwargs["model"] == "claude-3-haiku-20240307"
    assert kwargs["max_tokens"] == 50
    assert "grandmaster" in kwargs["system"].lower()
    assert kwargs["messages"][0]["role"] == "user"


def test_anthropic_temperature_clamped_to_unit_interval():
    engine, client = _make_engine_with_mock_client(text="e4")
    request = MoveRequest(
        fen=chess.Board().fen(), pgn=[], engine=EngineType.ANTHROPIC, temperature=5.0
    )
    run_async(engine.get_move(request))
    _, kwargs = client.messages.create.call_args
    assert 0.0 <= kwargs["temperature"] <= 1.0


def test_anthropic_falls_back_to_legal_move_when_response_garbage():
    # _extract_move returns a legal fallback move rather than raising when the
    # response contains no parseable move.
    engine, client = _make_engine_with_mock_client(text="no idea sorry")
    request = MoveRequest(
        fen=chess.Board().fen(), pgn=[], engine=EngineType.ANTHROPIC, temperature=0.5
    )
    response = run_async(engine.get_move(request))
    board = chess.Board()
    # The returned move must be legal in the starting position.
    assert board.parse_san(response.move) is not None


def test_anthropic_unavailable_raises():
    engine = AnthropicEngine("claude-3-haiku-20240307")
    request = MoveRequest(
        fen=chess.Board().fen(), pgn=[], engine=EngineType.ANTHROPIC, temperature=0.5
    )
    with pytest.raises(Exception):
        run_async(engine.get_move(request))


def test_anthropic_initialize_without_key_marks_unavailable(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    engine = AnthropicEngine("claude-3-haiku-20240307")
    run_async(engine.initialize())
    assert engine.available is False
