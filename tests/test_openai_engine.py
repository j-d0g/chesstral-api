"""Unit tests for OpenAIEngine with the OpenAI SDK fully mocked (B-16).

No real API key or network is used: the AsyncOpenAI client is replaced with an
AsyncMock so we can assert the request is built correctly and that a canned
response is parsed into a legal move.
"""

import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import chess
import pytest

from conftest import run_async
from core.types import MoveRequest, EngineType
from engines.openai_engine import OpenAIEngine


def _chat_completion(content):
    """Build a fake OpenAI chat-completion response object."""
    message = SimpleNamespace(content=content)
    choice = SimpleNamespace(message=message)
    return SimpleNamespace(choices=[choice])


def _make_engine_with_mock_client(content="e4", model="gpt-4o-mini"):
    engine = OpenAIEngine(model)
    client = MagicMock()
    client.chat.completions.create = AsyncMock(return_value=_chat_completion(content))
    engine.client = client
    engine.available = True
    return engine, client


def test_openai_get_move_parses_response():
    engine, client = _make_engine_with_mock_client(content="e4")
    request = MoveRequest(
        fen=chess.Board().fen(), pgn=[], engine=EngineType.OPENAI, temperature=0.5
    )
    response = run_async(engine.get_move(request))
    assert response.move == "e4"
    assert client.chat.completions.create.await_count >= 1


def test_openai_request_built_with_system_message_for_chat_models():
    engine, client = _make_engine_with_mock_client(content="Nf3", model="gpt-4o-mini")
    request = MoveRequest(
        fen=chess.Board().fen(), pgn=[], engine=EngineType.OPENAI, temperature=0.5
    )
    run_async(engine.get_move(request))

    _, kwargs = client.chat.completions.create.call_args
    assert kwargs["model"] == "gpt-4o-mini"
    roles = [m["role"] for m in kwargs["messages"]]
    assert "system" in roles and "user" in roles
    assert kwargs["max_tokens"] == 50
    assert "temperature" in kwargs


def test_openai_o1_request_omits_system_and_temperature():
    engine, client = _make_engine_with_mock_client(content="e4", model="o1-mini")
    request = MoveRequest(
        fen=chess.Board().fen(), pgn=[], engine=EngineType.OPENAI, temperature=0.5
    )
    run_async(engine.get_move(request))

    _, kwargs = client.chat.completions.create.call_args
    assert kwargs["model"] == "o1-mini"
    roles = [m["role"] for m in kwargs["messages"]]
    # o1 models receive a single user message and no temperature.
    assert roles == ["user"]
    assert "temperature" not in kwargs


def test_openai_unavailable_raises():
    engine = OpenAIEngine("gpt-4o-mini")
    # Not initialized: available is False and client is None.
    request = MoveRequest(
        fen=chess.Board().fen(), pgn=[], engine=EngineType.OPENAI, temperature=0.5
    )
    with pytest.raises(Exception):
        run_async(engine.get_move(request))


def test_openai_initialize_without_key_marks_unavailable(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    engine = OpenAIEngine("gpt-4o-mini")
    run_async(engine.initialize())
    assert engine.available is False
